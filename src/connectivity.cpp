#include "internal.hpp"
#include "index.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>

namespace geotrace::detail {
namespace {
constexpr auto absent = std::numeric_limits<std::size_t>::max();

struct Node {
    Layer layer;
    Paths64 shape;
    std::size_t parent;
};
class Graph {
    std::vector<Node> nodes;
    std::map<Layer, Index<std::int64_t>> indexes;

    std::size_t root(std::size_t i) {
        if (i == absent) return i;
        while (i != nodes[i].parent) {
            nodes[i].parent = nodes[nodes[i].parent].parent;
            i = nodes[i].parent;
        }
        return i;
    }
    void join(std::size_t a, std::size_t b) {
        a = root(a); b = root(b);
        if (a > b) std::swap(a, b);
        nodes[b].parent = a;
    }
public:
    Graph(const LayerGeometry& shapes, const Connectivity& c) {
        std::set<Layer> layers(c.conductors.begin(), c.conductors.end());
        for (const auto& contact : c.contacts) layers.insert(contact.cut);
        for (auto layer : layers) {
            const auto found = shapes.find(layer);
            if (found == shapes.end()) continue;
            std::vector<Entry<std::int64_t>> entries;
            for (auto& shape : components(found->second)) {
                const auto id = nodes.size();
                entries.emplace_back(toBox(Clipper2Lib::GetBounds(shape)), id);
                nodes.push_back({layer, std::move(shape), id});
            }
            indexes.emplace(layer, Index<std::int64_t>(entries.begin(), entries.end()));
        }
        for (const auto& contact : c.contacts) {
            const auto cuts = indexes.find(contact.cut);
            if (cuts == indexes.end()) continue;
            for (const auto& entry : cuts->second) {
                const auto id = entry.second;
                const auto first = overlaps(contact.first, nodes[id].shape);
                const auto second = overlaps(contact.second, nodes[id].shape);
                if (first.empty() || second.empty()) continue;
                for (auto i : first) join(id, i);
                for (auto i : second) join(id, i);
            }
        }
        for (std::size_t i = 0; i < nodes.size(); ++i) root(i);
    }

    std::vector<std::size_t> overlaps(Layer layer, const Paths64& shape) const {
        const auto found = indexes.find(layer);
        std::vector<std::size_t> result;
        if (found == indexes.end() || shape.empty()) return result;
        const auto filter = bgi::intersects(toBox(Clipper2Lib::GetBounds(shape)));
        for (auto it = found->second.qbegin(filter); it != found->second.qend(); ++it)
            if (area(intersect(nodes[it->second].shape, shape)) > 0) result.push_back(it->second);
        return result;
    }

    std::set<std::size_t> near(Layer layer, const Paths64& shape) const {
        std::set<std::size_t> result;
        for (auto node : overlaps(layer, shape)) result.insert(nodes[node].parent);
        return result;
    }

    std::size_t at(const Anchor& a) const {
        const auto found = indexes.find(a.layer);
        if (found == indexes.end()) return absent;
        std::size_t result = absent;
        const auto filter = bgi::intersects(toBox({a.point.x, a.point.y, a.point.x, a.point.y}));
        for (auto it = found->second.qbegin(filter); it != found->second.qend(); ++it) {
            const auto& shape = nodes[it->second].shape;
            if (Clipper2Lib::PointInPolygon(a.point, shape.front()) != Clipper2Lib::PointInPolygonResult::IsInside)
                continue;
            bool inHole = false;
            for (std::size_t i = 1; i < shape.size(); ++i)
                inHole |= Clipper2Lib::PointInPolygon(a.point, shape[i]) !=
                          Clipper2Lib::PointInPolygonResult::IsOutside;
            if (inHole) continue;
            if (result != absent) return absent;
            result = nodes[it->second].parent;
        }
        return result;
    }
};
struct Pins {
    std::set<std::string> nets;
    std::set<Layer> layers;
    std::map<std::size_t, std::vector<std::string>> peers;
};
}

void verify(const Connectivity& c, const LayerGeometry& expected, const LayerGeometry& observed,
            const LayerGeometry& coverage, Report& report) {
    auto& events = report.defects;
    if (c.anchors.empty()) return;
    const std::set<Layer> conductors(c.conductors.begin(), c.conductors.end());
    bool complete = c.completeCoverage;
    for (auto layer : conductors) complete &= coverage.contains(layer);
    for (const auto& contact : c.contacts) {
        if (!conductors.contains(contact.first) || !conductors.contains(contact.second) ||
            conductors.contains(contact.cut) || contact.first == contact.second)
            throw std::runtime_error("invalid conductor/contact layer rule");
        complete &= coverage.contains(contact.cut);
    }

    const Graph before(expected, c), after(observed, c);
    std::map<std::size_t, Pins> intended, actual;
    std::set<std::string> terminals;
    std::map<std::string, std::string> terminalNets;
    for (const auto& [net, names] : c.netlist.terminalsByNet)
        for (const auto& name : names)
            if (net.empty() || !terminalNets.emplace(folded(name), net).second)
                throw std::runtime_error("ambiguous netlist terminal: " + name);

    for (const auto& a : c.anchors) {
        const auto name = folded(a.terminal);
        const auto net = terminalNets.find(name);
        if (!terminals.insert(name).second || net == terminalNets.end() ||
            !conductors.contains(a.layer))
            throw std::runtime_error("invalid, duplicate or unmapped terminal: " + a.terminal);
        const auto prior = before.at(a);
        const auto current = after.at(a);
        if (prior != absent) {
            intended[prior].nets.insert(net->second);
            intended[prior].layers.insert(a.layer);
        }
        if (prior == absent || current == absent) continue;
        intended[prior].peers[current].push_back(name);
        actual[current].peers[prior].push_back(name);
        actual[current].nets.insert(net->second);
        actual[current].layers.insert(a.layer);
    }

    const auto mergedNets = [&](const Pins& group) {
        return group.nets.size() > 1 && std::ranges::all_of(group.peers, [&](const auto& peer) {
            return intended.at(peer.first).nets.size() == 1;
        });
    };
    std::set<std::size_t> splitWithEvidence, mergeWithEvidence;
    std::vector<Defect> electrical;
    for (auto& event : events) {
        const auto layer = event.layers.front();
        const auto prior = before.near(layer, event.geometry);
        const auto current = after.near(layer, event.geometry);
        const auto neighborhood = offset(event.geometry, 1);
        const auto nearby = [&](const Graph& graph) {
            auto roots = graph.near(layer, neighborhood);
            for (const auto& contact : c.contacts) {
                if (contact.cut != layer) continue;
                for (auto conductor : {contact.first, contact.second}) {
                    const auto hits = graph.near(conductor, event.geometry);
                    roots.insert(hits.begin(), hits.end());
                }
            }
            return roots;
        };
        const auto oppositeAfter = nearby(after);
        const auto oppositeBefore = nearby(before);
        const auto hits = [](const auto& a, const auto& b) {
            return std::ranges::count_if(a, [&](const auto& peer) { return b.contains(peer.first); });
        };
        std::set<std::string> names, open, shorted;
        std::set<Layer> openLayers{layer}, shortLayers{layer};
        for (auto id : prior) {
            const auto found = intended.find(id);
            if (found == intended.end()) continue;
            const auto& group = found->second;
            names.insert(group.nets.begin(), group.nets.end());
            if (group.nets.size() != 1 || group.peers.size() < 2) continue;
            if (complete && !event.coverageEdge) splitWithEvidence.insert(id);
            if (hits(group.peers, oppositeAfter) > 1) {
                open.insert(group.nets.begin(), group.nets.end());
                openLayers.insert(group.layers.begin(), group.layers.end());
            }
        }
        for (auto id : current) {
            const auto found = actual.find(id);
            if (found == actual.end()) continue;
            const auto& group = found->second;
            names.insert(group.nets.begin(), group.nets.end());
            if (!mergedNets(group)) continue;
            if (complete && !event.coverageEdge) mergeWithEvidence.insert(id);
            if (hits(group.peers, oppositeBefore) > 1) {
                shorted.insert(group.nets.begin(), group.nets.end());
                shortLayers.insert(group.layers.begin(), group.layers.end());
            }
        }
        event.nets.assign(names.begin(), names.end());
        if (!complete || event.coverageEdge) continue;
        const auto addEvent = [&](const auto& nets, const auto& layers, std::string kind) {
            if (nets.empty()) return;
            auto copy = event;
            copy.kind = std::move(kind);
            copy.electrical = true;
            copy.nets.assign(nets.begin(), nets.end());
            copy.layers.assign(layers.begin(), layers.end());
            electrical.push_back(std::move(copy));
        };
        addEvent(open, openLayers, "open");
        addEvent(shorted, shortLayers, "short");
    }
    const auto recordChange = [&](std::string kind, const Pins& group) {
        ConnectivityChange change{std::move(kind), {group.nets.begin(), group.nets.end()}, {}};
        for (const auto& peer : group.peers) {
            auto terminals = peer.second;
            std::ranges::sort(terminals);
            change.terminalGroups.push_back(std::move(terminals));
        }
        std::ranges::sort(change.terminalGroups);
        report.connectivityChanges.push_back(std::move(change));
    };
    for (auto root : splitWithEvidence) recordChange("open", intended.at(root));
    for (auto root : mergeWithEvidence) recordChange("short", actual.at(root));
    events.insert(events.end(), std::make_move_iterator(electrical.begin()),
                  std::make_move_iterator(electrical.end()));
}
}
