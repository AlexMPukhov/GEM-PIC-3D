// Particle species of the bunches: a name, the mass and the charge of one particle, and the proper lifetime of
// an unstable particle. Built in: electron, positron, proton, antiproton, muon-, muon+, pion-, pion+ (aliases
// mu-, mu+, pi-, pi+); any other species is a deck block
//   species { name = ...; mass = ...; charge = ...; lifetime = ...; decay = true | false }
// (further blocks species2, species3, ...), used by bunch.species = <name>.
#pragma once
#include <cmath>
#include <string>

struct SpeciesDef {
    std::string name;
    double mass = 1;         // m_e
    double q = -1;           // e
    double lifetime = 0;     // proper lifetime [s]; 0: stable
    bool decay = true;       // unstable particles decay (the default of bunch.decay)
};
// masses and lifetimes: CODATA 2018 (m_p / m_e) and PDG 2024 (muon, charged pion; m c^2 in MeV over m_e c^2)
constexpr double MEC2_MEV = 0.51099895;
constexpr double MUON_MEV = 105.6583755, PION_MEV = 139.57039, MUON_LIFETIME = 2.1969811e-6, PION_LIFETIME = 2.6033e-8;
// uniform number in (0, 1) from a key (splitmix64): the decay time of a particle depends only on its bunch's
// seed and its index in the bunch, not on the number of ranks or on the steps
inline unsigned long long species_mix(unsigned long long key) {
    unsigned long long z = key + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
inline double decay_uniform(unsigned long long seed, unsigned long long index) {
    return (double(species_mix(species_mix(seed) + index) >> 11) + 0.5) / 9007199254740992.0;
}
// proper time of the decay of particle `index` of a bunch: exponential with the lifetime tau
inline double decay_time(double tau, unsigned long long seed, unsigned long long index) {
    return -tau * std::log(decay_uniform(seed, index));
}
