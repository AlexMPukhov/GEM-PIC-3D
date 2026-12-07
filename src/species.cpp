// Species of the bunches (species.hpp): the built-in particles and the deck blocks species, species2, ...
#include <cmath>
#include "sim_internal.hpp"

static std::vector<SpeciesDef> builtin_species() {
    const double mu = MUON_MEV / MEC2_MEV, pi = PION_MEV / MEC2_MEV, mp = 1836.15267343;
    return {{"electron", 1, -1, 0, true, "", false},      {"positron", 1, 1, 0, true, "", false},
            {"proton", mp, 1, 0, true, "", false},        {"antiproton", mp, -1, 0, true, "", false},
            {"muon-", mu, -1, MUON_LIFETIME, true, "electron", true}, {"muon+", mu, 1, MUON_LIFETIME, true, "positron", true},
            {"pion-", pi, -1, PION_LIFETIME, true, "muon-", false}, {"pion+", pi, 1, PION_LIFETIME, true, "muon+", false}};
}
static std::string species_alias(const std::string& n) {
    if (n == "mu-") return "muon-";
    if (n == "mu+") return "muon+";
    if (n == "pi-") return "pion-";
    if (n == "pi+") return "pion+";
    return n;
}

void Config::parse_species(const Deck& d) {
    species_defs = builtin_species();
    for (int k = 1; d.has_block(k == 1 ? "species" : "species" + std::to_string(k)); ++k) {
        const std::string b = k == 1 ? "species" : "species" + std::to_string(k);
        SpeciesDef s;
        s.name = d.str(b, "name");
        if (find_species(s.name)) throw std::runtime_error(b + ".name: '" + s.name + "' is a built-in particle or given twice");
        s.mass = d.num(b, "mass", Kind::Mass) / me_SI;
        if (!(s.mass > 0)) throw std::runtime_error(b + ".mass must be positive");
        s.q = d.num(b, "charge", Kind::None);
        if (s.q == 0 || !std::isfinite(s.q)) throw std::runtime_error(b + ".charge (in e) must not be zero");
        s.lifetime = d.num(b, "lifetime", Kind::Time, 0.0);
        if (s.lifetime < 0) throw std::runtime_error(b + ".lifetime must be >= 0 (0: stable)");
        s.decay = d.flag(b, "decay", true);
        s.daughter = d.str(b, "daughter", "");
        const std::string mode = d.str(b, "decay_mode", "two_body");
        if (mode != "two_body" && mode != "michel") throw std::runtime_error(b + ".decay_mode must be two_body or michel");
        s.michel = mode == "michel";
        species_defs.push_back(s);
    }
    // daughter: a known lighter species of the same charge (two-body decay with a massless neutral particle)
    for (auto& s : species_defs) {
        if (s.daughter.empty()) continue;
        const SpeciesDef* t = find_species(s.daughter);
        if (!t) throw std::runtime_error("species " + s.name + ": daughter '" + s.daughter + "' is not a known particle");
        if (!(t->mass < s.mass) || t->q != s.q) throw std::runtime_error("species " + s.name + ": the daughter " + t->name + " must be lighter and have the same charge");
        if (!(s.lifetime > 0)) throw std::runtime_error("species " + s.name + ": daughter needs a lifetime");
        s.daughter = t->name;
    }
}
const SpeciesDef* Config::find_species(const std::string& name) const {
    const std::string n = species_alias(name);
    for (const auto& s : species_defs) if (s.name == n) return &s;
    return nullptr;
}
const SpeciesDef* Config::match_species(double mass, double q) const {
    for (const auto& s : species_defs)
        if (std::fabs(s.mass / mass - 1) < 1e-3 && std::fabs(s.q / q - 1) < 1e-3) return &s;
    return nullptr;
}
