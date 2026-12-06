// Particle species of the bunches: a name, the mass and the charge of one particle, and the proper lifetime of
// an unstable particle. Built in: electron, positron, proton, antiproton, muon-, muon+, pion-, pion+ (aliases
// mu-, mu+, pi-, pi+); any other species is a deck block
//   species { name = ...; mass = ...; charge = ...; lifetime = ...; decay = true | false }
// (further blocks species2, species3, ...), used by bunch.species = <name>.
#pragma once
#include <cmath>
#include <string>
#include "portable.hpp"

struct SpeciesDef {
    std::string name;
    double mass = 1;         // m_e
    double q = -1;           // e
    double lifetime = 0;     // proper lifetime [s]; 0: stable
    bool decay = true;       // unstable particles decay (the default of bunch.decay)
    std::string daughter;    // two-body decay into this species and a massless neutral particle (pions: muon + nu)
};
// masses and lifetimes: CODATA 2018 (m_p / m_e) and PDG 2024 (muon, charged pion; m c^2 in MeV over m_e c^2)
constexpr double MEC2_MEV = 0.51099895;
constexpr double MUON_MEV = 105.6583755, PION_MEV = 139.57039, MUON_LIFETIME = 2.1969811e-6, PION_LIFETIME = 2.6033e-8;
// uniform number in (0, 1) from a key (splitmix64): the decay time of a particle depends only on its bunch's
// seed and its index in the bunch, not on the number of ranks or on the steps
HD inline unsigned long long species_mix(unsigned long long key) {
    unsigned long long z = key + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
HD inline double decay_uniform(unsigned long long seed, unsigned long long index) {
    return (double(species_mix(species_mix(seed) + index) >> 11) + 0.5) / 9007199254740992.0;
}
// proper time of the decay of particle `index` of a bunch: exponential with the lifetime tau
inline double decay_time(double tau, unsigned long long seed, unsigned long long index) {
    return -tau * std::log(decay_uniform(seed, index));
}

// Two-body decay parent -> daughter + massless neutral particle (pi -> mu nu). Momenta in units of the particle's
// own m c. pstar: momentum of the daughter in the rest frame of the parent, (M^2 - m^2) / (2 M m) in m c of the
// daughter; isotropic there (cos theta and phi from the key: bunch seed and particle id), then the boost with
// the parent's velocity. The parent's p / (M c) = (ux, uy, uz) is replaced by the daughter's p / (m c).
constexpr unsigned long long DECAY_KEY_COS = 0x5DEECE66Dull, DECAY_KEY_PHI = 0xB5297A4Dull, DECAY_KEY_LIFE = 0x1B873593ull;
HD inline void decay_two_body(double pstar, unsigned long long seed, unsigned long long id, double& ux, double& uy, double& uz) {
    const double ct = 2 * decay_uniform(seed ^ DECAY_KEY_COS, id) - 1, st = ::sqrt(1 - ct * ct);
    const double ph = 6.283185307179586 * decay_uniform(seed ^ DECAY_KEY_PHI, id);
    const double qx = pstar * st * ::cos(ph), qy = pstar * st * ::sin(ph), qz = pstar * ct, es = ::sqrt(1 + pstar * pstar);
    const double g = ::sqrt(1 + ux * ux + uy * uy + uz * uz);
    const double f = (ux * qx + uy * qy + uz * qz) / (g + 1) + es;      // p' = p* + u ((u . p*) / (gamma + 1) + E*)
    ux = qx + ux * f; uy = qy + uy * f; uz = qz + uz * f;
}
