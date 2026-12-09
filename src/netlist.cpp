#include "internal.hpp"

#include <cctype>
#include <set>
#include <sstream>
#include <stdexcept>

namespace geotrace::detail {
std::string folded(std::string_view text) {
    std::string result(text);
    for (char& c : result) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    return result;
}
}

namespace geotrace {
std::string Netlist::netOf(std::string_view terminal) const {
    const auto key = detail::folded(terminal);
    for (const auto& [net, terminals] : terminalsByNet)
        for (const auto& candidate : terminals)
            if (key == detail::folded(candidate)) return net;
    return {};
}

Netlist readSpice(std::istream& stream) {
    Netlist result;
    std::set<std::string> devices;
    const auto parse = [&](const std::string& line) {
        std::istringstream fields(line);
        std::string device;
        if (!(fields >> device)) return;
        device = detail::folded(device);
        if (device[0] == '.') {
            if (device == ".SUBCKT" || device == ".ENDS" || device == ".INC" ||
                device == ".INCLUDE" || device == ".LIB" || device == ".CONNECT" ||
                device == ".ALIAS")
                throw std::runtime_error("supply a flattened, self-contained SPICE netlist");
            return;
        }
        const std::string two = "RCLDIVB";
        const std::string four = "MEGS";
        int count{};
        if (two.find(device[0]) != std::string::npos) count = 2;
        else if (four.find(device[0]) != std::string::npos) count = 4;
        else throw std::runtime_error("unsupported SPICE device: " + device);
        if (!devices.insert(device).second) throw std::runtime_error("duplicate SPICE device: " + device);
        for (int pin = 1; pin <= count; ++pin) {
            std::string net;
            if (!(fields >> net)) throw std::runtime_error("missing SPICE terminal on " + device);
            result.terminalsByNet[detail::folded(net)].push_back(device + ":" + std::to_string(pin));
        }
        std::string value;
        if (!(fields >> value))
            throw std::runtime_error("missing SPICE model or value on " + device);
    };

    std::string line, pending;
    while (std::getline(stream, line)) {
        const auto first = line.find_first_not_of(" \t\r");
        if (first == std::string::npos || line[first] == '*') continue;
        const auto comment = line.find_first_of(";$", first);
        if (comment != std::string::npos) line.erase(comment);
        if (line.size() <= first) continue;
        if (line[first] == '+') {
            if (pending.empty()) throw std::runtime_error("orphan SPICE continuation line");
            pending += " " + line.substr(first + 1);
        } else {
            parse(pending);
            pending = line.substr(first);
            if (detail::folded(pending) == ".END") break;
        }
    }
    parse(pending);
    if (stream.bad()) throw std::runtime_error("SPICE input read failed");
    return result;
}

}
