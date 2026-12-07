// Tests: bunch particles of any charge and mass (bunch.species, blocks species), decay of unstable particles.
#include "test_util.hpp"
#include "sim_kernels.hpp"

// one particle through the push kernel in uniform grid fields E_z = Ez, B_z = Bz, from z = 0 to z = Z
static Particle push_uniform(double Ez, double Bz, double qm, Particle p, double Z, double dz_push) {
    const int nx = 4, ny = 4, ns = 8;
    const double h = 100;
    std::vector<float> F(size_t(6) * (ns + 2) * nx * ny, 0.0f);
    for (int n = 0; n < ns + 2; ++n)
        for (int i = 0; i < nx * ny; ++i) {
            F[(size_t(2) * (ns + 2) + n) * nx * ny + i] = float(Ez);
            F[(size_t(5) * (ns + 2) + n) * nx * ny + i] = float(Bz);
        }
    PushCtx c{};
    c.F = F.data(); c.a = 0; c.ns = ns; c.N = ns + 1; c.nx = nx; c.ny = ny; c.nk = nx * ny; c.self = 1; c.yf = 1;
    c.dx = c.dy = 1; c.Lx = c.Ly = 4;
    c.zax.uniform = 1; c.zax.x0 = 0; c.zax.ih = 1 / h; c.zax.n = ns + 1;
    c.dz_push = dz_push; c.push_phase = 1; c.zhand = -1e300; c.zmax = 1e300; c.ylo = -1e300; c.yhi = 1e300;
    c.s1 = Z; c.vz_min = 0; c.freeze = 0; c.hmin = 1e300;
    p.qm = qm; p.alive = 1; p.sp = 0;
    push_one(c, p, 0.0);
    return p;
}

// 33. Orbits in uniform fields for any charge-to-mass ratio (push kernel; momenta u = p / (m c), q/m in e/m_e).
//     (a) E_z: gamma(z) = gamma_0 + (q/m) E z exactly; the slippage zeta - zeta_0 = z - (u_1 - u_0) / ((q/m) E)
//     with the exact (gamma - u_z)/u_z (no 1/(2 gamma^2)); the proper time (acosh gamma_1 - acosh gamma_0) /
//     ((q/m) E), which the decay uses. A muon from beta = 0.6 to gamma = 3, and a particle with q = 2 e,
//     m = 7.3 m_e decelerated from gamma = 2 to 1.3 (beta 0.87 -> 0.64).
//     (b) B_z: the transverse momentum turns by theta = (q/m) B z / u_z, the orbit is a helix.
void test_species_orbits() {
    struct Case { const char* name; double qm, g0, g1; };
    const double mu = MUON_MEV / MEC2_MEV;
    for (const Case& k : {Case{"muon-, beta 0.6 -> gamma 3", -1 / mu, 1.25, 3.0}, Case{"q = 2 e, m = 7.3 m_e, gamma 2 -> 1.3", 2 / 7.3, 2.0, 1.3}}) {
        const double Z = 100, Ez = double(float((k.g1 - k.g0) / (Z * k.qm))), a = k.qm * Ez;
        const double u0 = std::sqrt(k.g0 * k.g0 - 1), g1 = k.g0 + a * Z, u1 = std::sqrt(g1 * g1 - 1);
        Particle p{};
        p.pz = u0; p.zeta = 600; p.x = p.y = 2; p.life = 1e6;
        const Particle r = push_uniform(Ez, 0, k.qm, p, Z, 0.25);
        const std::string tag = strf("uniform E_z (%s): ", k.name);
        close(tag + "gamma = gamma_0 + (q/m) E z", gamma_of(r), g1, 1e-9);
        close(tag + "slippage, exact (gamma - u_z)/u_z", r.zeta - 600, Z - (u1 - u0) / a, 1e-8);
        close(tag + "proper time (acosh g_1 - acosh g_0) m/(q E)", 1e6 - r.life, (std::acosh(g1) - std::acosh(k.g0)) / a, 1e-8);
    }
    for (double qm : {-1 / mu, 2 / 7.3}) {
        const double Z = 200, pz = 1.2, px0 = 0.3, py0 = -0.1, Bz = double(float(2.5 * pz / (Z * qm))), th = qm * Bz * Z / pz;
        Particle p{};
        p.px = px0; p.py = py0; p.pz = pz; p.zeta = 700; p.x = p.y = 2;
        const Particle r = push_uniform(0, Bz, qm, p, Z, 0.25);
        const double px1 = px0 * std::cos(th) + py0 * std::sin(th), py1 = -px0 * std::sin(th) + py0 * std::cos(th);
        const double x1 = 2 + (px0 * std::sin(th) + py0 * (1 - std::cos(th))) / (qm * Bz);
        const double y1 = 2 + (py0 * std::sin(th) - px0 * (1 - std::cos(th))) / (qm * Bz);
        const double g = std::sqrt(1 + px0 * px0 + py0 * py0 + pz * pz);
        const std::string tag = strf("uniform B_z (q/m = %.4g, turn of %.3g rad): ", qm, th);
        const double dp = std::hypot(r.px - px1, r.py - py1) / std::hypot(px0, py0), dr = std::hypot(r.x - x1, r.y - y1) / std::hypot(x1 - 2, y1 - 2);
        check(dp < 1e-9, tag + "momentum on the helix", dp, 0, 1e-9);
        check(dr < 1e-9, tag + "position on the helix", dr, 0, 1e-9);
        close(tag + "slippage -(gamma - u_z) z / u_z", r.zeta - 700, -(g - pz) * Z / pz, 1e-10);
    }
}

// one particle of a bunch block through a quadrupole of the whole simulation (the loader sets q/m)
static double quad_end(Config::Bunch b, double G, double L, bool y) {
    Config c = base(4, 4, 8, 200, 200, 400);
    c.move_x = c.move_y = false; c.dz = L / 4; c.dz_push = L / 4; c.z_end = L; c.self_fields = false;
    Magnet m{};
    m.kind = 0; m.z0 = 0; m.z1 = L; m.g = G; m.R = 1e300; m.dsmax = 0.02 * L;
    c.magnets = {m};
    b.charge = 1e-18; b.nmacro = 1; b.zeta_center = 350; b.x0 = y ? 0 : 1; b.y0 = y ? 1 : 0;
    c.bunches = {b};
    Simulation sim(c, comm);
    sim.init();
    while (!sim.finished()) sim.step();
    const Particle p = sim.host_particles()[0];
    return y ? p.y + sim.Y0 : p.x + sim.X0;
}

// 34. The species of a bunch in the whole simulation. (a) A quadrupole with G = -k u m / q (sqrt(k) L = 1) focuses
//     any particle in x: x = x0 cos(1), y = y0 cosh(1); muon+ and a particle with q = -2 e, m = 7.3 m_e at gamma = 3.
//     (b) The deck: bunch.species = muon- gives the PDG mass and lifetime, energy = 1 GeV is the kinetic energy;
//     a block species with mass, charge, lifetime. (c) The fields of a bunch of charge Q do not depend on the
//     charge of one particle: q = 2 e, m = 7.3 m_e against positrons (same Q, gamma), and it has half the particles.
//     (d) bunches.txt: Q and the kinetic energy (gamma - 1) m c^2 of muons.
void test_species_bunch() {
    const double mu = MUON_MEV / MEC2_MEV, L = 2000, k = 1 / (L * L), g = 3, u = std::sqrt(g * g - 1);
    struct Sp { const char* name; double q, mass; };
    for (const Sp& s : {Sp{"muon+", 1, mu}, Sp{"q = -2 e, m = 7.3 m_e", -2, 7.3}}) {
        Config::Bunch b;
        b.q = s.q; b.mass = s.mass; b.gamma = g;
        const double G = -k * u * s.mass / s.q;
        close(strf("quadrupole, %s: x = x0 cos(sqrt(k) L)", s.name), quad_end(b, G, L, false), std::cos(1.0), 1e-4);
        close(strf("quadrupole, %s: y = y0 cosh(sqrt(k) L)", s.name), quad_end(b, G, L, true), std::cosh(1.0), 1e-4);
    }
    {
        Config c = base(8, 8, 9, 100, 100, 100);
        Deck d;
        d.set_code_units(c.Lu, c.Tu, c.nc);
        d.read_constants();
        int line = 1;
        auto set = [&](const char* b, const char* key, const char* v) { d.set(b, key, v, line++); };
        set("species", "name", "alpha"); set("species", "mass", "3.727379 GeV/c^2"); set("species", "charge", "2");
        set("species", "lifetime", "1 ns");
        set("bunch", "species", "muon-"); set("bunch", "charge", "1 pC"); set("bunch", "energy", "1 GeV");
        set("bunch", "sigma_x", "5 um"); set("bunch", "sigma_z", "5 um");
        set("bunch2", "species", "alpha"); set("bunch2", "charge", "1 pC"); set("bunch2", "gamma", "5");
        set("bunch2", "sigma_x", "5 um"); set("bunch2", "sigma_z", "5 um"); set("bunch2", "decay", "false");
        set("bunch3", "species", "pi+"); set("bunch3", "charge", "1 pC"); set("bunch3", "gamma", "5");
        set("bunch3", "sigma_x", "5 um"); set("bunch3", "sigma_z", "5 um");
        c.parse_species(d);
        c.parse_bunches(d);
        const Config::Bunch& m = c.bunches[0];
        close("deck, species = muon-: mass [m_e]", m.mass, 206.7682830, 1e-9);
        close("deck, species = muon-: lifetime [s]", m.lifetime * c.Tu, 2.1969811e-6, 1e-12);
        close("deck, species = muon-: energy = 1 GeV is kinetic, gamma", m.gamma, 1 + 1000 / 105.6583755, 1e-12);
        check(m.q == -1, "deck, species = muon-: charge [e]", m.q, -1, 0);
        close("deck, block species (3.727379 GeV/c^2, charge 2): mass [m_e]", c.bunches[1].mass, 3727.379 / MEC2_MEV, 1e-9);
        check(c.bunches[1].q == 2 && c.bunches[1].lifetime == 0, "deck, block species: charge 2 e, decay = false", c.bunches[1].q, 2, 0);
        close("deck, species = pi+: lifetime [s]", c.bunches[2].lifetime * c.Tu, 2.6033e-8, 1e-12);
        close("deck, species = pi+: mass [m_e]", c.bunches[2].mass, 139.57039 / MEC2_MEV, 1e-12);
    }
    auto run = [&](double q, double mass, double& W, double& Q, double& E) {
        const double sig = 6.0, Lw = 96;
        Config c = base(32, 32, 65, 30 * sig, 30 * sig, Lw);
        Config::Bunch b;
        b.q = q; b.mass = mass; b.gamma = 1000; b.sigx = b.sigy = sig; b.sigz = 6; b.charge = 10e-12; b.nmacro = 50000;
        b.zeta_center = 0.5 * Lw;
        c.bunches = {b};
        c.dz = 50; c.dz_push = 50; c.freeze_bunch = true;
        Simulation sim(c, comm);
        sim.init();
        sim.step();
        W = 0;
        for (const auto& p : sim.host_particles()) W += p.w;
        FILE* f = std::tmpfile();
        sim.write_bunches(f, false);
        std::rewind(f);
        char name[64]; long st, n; double z;
        Q = E = 0;
        if (std::fscanf(f, "%ld %lf %63s %ld %lf %lf", &st, &z, name, &n, &Q, &E) != 6) Q = E = -1;
        std::fclose(f);
        return sim.F.host();
    };
    double W1, W2, Q1, Q2, E1, E2;
    const std::vector<float> a = run(1, 1, W1, Q1, E1), b = run(2, 7.3, W2, Q2, E2);
    double dmax = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) { dmax = std::max(dmax, double(std::fabs(a[i] - b[i]))); m = std::max(m, double(std::fabs(a[i]))); }
    check(m > 0 && dmax < 1e-5 * m, "bunch of q = 2 e particles: fields = those of positrons of the same Q", dmax / m, 0, 1e-5);
    close("bunch of q = 2 e particles: half the number of particles", W2, 0.5 * W1, 1e-12);
    close("bunches.txt, q = 2 e, m = 7.3 m_e: Q [pC]", Q2, 10.0, 1e-6);
    close("bunches.txt, q = 2 e, m = 7.3 m_e: kinetic energy [MeV]", E2, 999 * 7.3 * MEC2_MEV, 1e-6);
}

// 35. Decay. 200000 test particles of a species with c tau = 500 k0^-1 drift at gamma = 3 (u = 2.83): the
//     surviving fraction on the planes z = 1/5 ... 2 decay lengths against exp(-z / (u c tau)) (time dilation:
//     t / (gamma tau) = z / (u c tau)), within 4 standard deviations of the binomial; with bunch.decay = false
//     (lifetime 0) all survive. The decay time of a particle is drawn once from its bunch's seed and its index.
void test_species_decay() {
    const double g = 3, u = std::sqrt(g * g - 1), ctau = 500, Ld = u * ctau;
    for (int on = 1; on >= 0; --on) {
        Config c = base(4, 4, 8, 200, 200, 400);
        c.move_x = c.move_y = false; c.dz = Ld / 5; c.dz_push = Ld / 5; c.z_end = 2 * Ld; c.self_fields = false;
        Config::Bunch b;
        b.q = 1; b.mass = PION_MEV / MEC2_MEV; b.lifetime = on ? ctau : 0; b.gamma = g;
        b.charge = 1e-15; b.nmacro = 200000; b.sigx = b.sigy = 1; b.sigz = 3; b.zeta_center = 380;
        c.bunches = {b};
        Simulation sim(c, comm);
        sim.init();
        double worst = 0, f10 = 0;
        long n0 = 0;
        for (int k = 0; k <= 10; ++k) {
            double n = 0;
            for (const auto& p : sim.host_particles()) if (p.alive == 1) n += 1;
            comm.allreduce_sum(&n, 1);
            if (k == 0) n0 = long(n);
            const double f = n / n0, th = on ? std::exp(-sim.s / Ld) : 1.0;
            if (on && k > 0) worst = std::max(worst, std::fabs(f - th) / std::sqrt(th * (1 - th) / n0));
            if (k == 10) f10 = f;
            if (k < 10) sim.step();
        }
        if (on) {
            check(n0 == 200000, "decay: all particles loaded", double(n0), 200000, 0);
            check(worst < 4, "decay, gamma = 3: surviving fraction = exp(-z/(u c tau)), worst of 10 planes [sigma]", worst, 0, 4);
            close("decay, gamma = 3: surviving fraction after 2 decay lengths", f10, std::exp(-2.0), 0.03);
        } else check(f10 == 1, "decay = false: all particles survive", f10, 1, 0);
    }
}

// 36. Decay with products: pi+ -> mu+ nu, one pion macroparticle becomes one muon macroparticle.
//     Monoenergetic collinear pions (gamma = 3, c tau = 500, no fields), 200 000 macroparticles, steps of 1/5 of
//     the decay length (the decay point inside a sub-step is reconstructed). References: two-body kinematics.
//     In the pion rest frame the muon has p* = (M^2 - m^2) / (2 M) = 29.792 MeV/c, isotropic, so in the lab
//     (a) the muon energy is uniform between gamma (E* - beta p*) and gamma (E* + beta p*),
//     (b) the angle to the pion direction is at most asin(p* / (m_mu u_pi)) (for u_pi > p* / m_mu),
//     (c) the transverse momentum is that of the rest frame: <p_x^2> = p*^2 / 3,
//     (d) the number of muons on the plane z is N_0 (1 - exp(-z / (u c tau))); pions + muons = N_0, the charge
//         sum(w q) does not change; with unstable muons (c tau_mu = 800) the number is the integral over the
//         decay point and the muon direction of exp(-(z - z') / (c tau_mu u_z)).
//     (e) deck: a pion bunch gets its product bunch <name>_muon+; decay_products = false: none.
void test_species_products() {
    const double M = PION_MEV / MEC2_MEV, m = MUON_MEV / MEC2_MEV;
    const double ps = (M * M - m * m) / (2 * M * m), es = (M * M + m * m) / (2 * M * m);   // p*, E* in m_mu c, m_mu c^2
    close("pi -> mu nu: muon momentum in the pion rest frame [MeV/c]", ps * MUON_MEV, 29.792, 2e-5);
    const double g = 3, u = std::sqrt(g * g - 1), ctau = 500, Ld = u * ctau, ctmu = 800;
    for (int var = 0; var < 2; ++var) {                // 0: stable muons, 1: muons with c tau = 800
        Config c = base(4, 4, 8, 4000, 4000, 400);
        c.move_x = c.move_y = false; c.dz = Ld / 5; c.dz_push = Ld / 5; c.z_end = 2 * Ld; c.self_fields = false;
        Config::Bunch b, d;
        b.q = 1; b.mass = M; b.lifetime = ctau; b.gamma = g; b.daughter = 1;
        b.charge = 1e-15; b.nmacro = 200000; b.sigx = b.sigy = 1; b.sigz = 3; b.zeta_center = 380; b.seed = 7;
        d.name = "muons"; d.q = 1; d.mass = m; d.lifetime = var ? ctmu : 0; d.gamma = g * es; d.product = true; d.seed = 7;
        c.bunches = {b, d};
        Simulation sim(c, comm);
        sim.init();
        double worst = 0, q0 = 0, dq = 0, nsum_bad = 0, n0 = 0, w0 = 0;
        std::vector<Particle> last;
        for (int k = 0; k <= 10; ++k) {
            double v[3] = {0, 0, 0};                   // pions, muons, sum(w q)
            const std::vector<Particle> P = sim.host_particles();
            for (const auto& p : P) if (p.alive == 1) { v[p.sp == 0 ? 0 : 1] += 1; v[2] += p.w * p.q; if (!w0) w0 = p.w; }
            comm.allreduce_sum(v, 3);
            if (k == 0) { n0 = v[0]; q0 = v[2]; }
            // reference number of muons on this plane
            double th = 1 - std::exp(-sim.s / Ld);
            if (var) {
                th = 0;
                const int nz = 400, nc = 200;
                for (int i = 0; i < nz; ++i) {
                    const double zp = (i + 0.5) * sim.s / nz;
                    double a = 0;
                    for (int j = 0; j < nc; ++j) a += std::exp(-(sim.s - zp) / (ctmu * (g * ps * (-1 + (j + 0.5) * 2.0 / nc) + u * es)));
                    th += std::exp(-zp / Ld) / Ld * a / nc * sim.s / nz;
                }
            }
            if (k > 0) worst = std::max(worst, std::fabs(v[1] / n0 - th) / std::sqrt(th * (1 - th) / n0));
            if (!var) { nsum_bad += std::fabs(v[0] + v[1] - n0); dq = std::max(dq, std::fabs(v[2] / q0 - 1)); }
            if (k == 10) last = P;
            if (k < 10) sim.step();
        }
        if (var) {
            check(worst < 4, "pi -> mu -> (decay): number of muons on 10 planes against the integral [sigma]", worst, 0, 4);
            continue;
        }
        check(n0 == 200000, "pi -> mu: all pions loaded", n0, 200000, 0);
        check(worst < 4, "pi -> mu: number of muons = N0 (1 - exp(-z/(u c tau))), worst of 10 planes [sigma]", worst, 0, 4);
        check(nsum_bad == 0, "pi -> mu: pions + muons = N0 on every plane (no breeding, no loss)", nsum_bad, 0, 0);
        check(dq < 1e-12, "pi -> mu: charge sum(w q) unchanged", dq, 0, 1e-12);
        // the muons at the end (serial test: one rank holds them all)
        const double glo = g * es - u * ps, ghi = g * es + u * ps, thmax = std::asin(ps / u);
        std::vector<double> G;
        double gmin = 1e300, gmax = 0, amax = 0, px2 = 0, py2 = 0, bad = 0;
        for (const auto& p : last) {
            if (p.alive != 1 || p.sp == 0) continue;
            const double gg = std::sqrt(1 + p.px * p.px + p.py * p.py + p.pz * p.pz);
            G.push_back(gg); gmin = std::min(gmin, gg); gmax = std::max(gmax, gg);
            amax = std::max(amax, std::atan2(std::hypot(p.px, p.py), p.pz));
            px2 += p.px * p.px; py2 += p.py * p.py;
            if (p.sp != -1 || std::fabs(p.qm * m - 1) > 1e-14 || p.w != w0 || p.q != 1) bad += 1;
        }
        const double n = double(G.size());
        std::sort(G.begin(), G.end());
        double ks = 0, gm = 0;
        for (size_t i = 0; i < G.size(); ++i) {
            const double F = (G[i] - glo) / (ghi - glo);
            ks = std::max(ks, std::max(std::fabs(F - i / n), std::fabs((i + 1) / n - F)));
            gm += G[i] / n;
        }
        check(bad == 0, "pi -> mu: every muon has the pion's weight and charge, q/m of the muon", bad, 0, 0);
        check(gmin >= glo * (1 - 1e-12) && gmin < glo + 1e-3 * (ghi - glo), "pi -> mu: lowest muon gamma = gamma (E* - beta p*) / m_mu", gmin, glo, 1e-3);
        check(gmax <= ghi * (1 + 1e-12) && gmax > ghi - 1e-3 * (ghi - glo), "pi -> mu: highest muon gamma = gamma (E* + beta p*) / m_mu", gmax, ghi, 1e-3);
        check(ks * std::sqrt(n) < 1.95, "pi -> mu: flat energy spectrum, Kolmogorov-Smirnov D sqrt(n) (0.1 % level: 1.95)", ks * std::sqrt(n), 0, 1.95);
        check(std::fabs(gm - g * es) < 4 * (ghi - glo) / std::sqrt(12 * n), "pi -> mu: mean muon gamma = gamma E* / m_mu (4 sigma)", gm, g * es, 4 * (ghi - glo) / std::sqrt(12 * n));
        check(amax <= thmax * (1 + 1e-12) && amax > thmax * (1 - 1e-3), "pi -> mu: largest angle = asin(p* / (m_mu u_pi)) [rad]", amax, thmax, 1e-3);
        close("pi -> mu: rms p_x = p* / sqrt(3) [m_mu c]", std::sqrt(px2 / n), ps / std::sqrt(3.0), 0.01);
        close("pi -> mu: rms p_y = p* / sqrt(3) [m_mu c]", std::sqrt(py2 / n), ps / std::sqrt(3.0), 0.01);
    }
    {
        Config c = base(16, 16, 33, 100, 100, 64);
        Deck d;
        d.set_code_units(c.Lu, c.Tu, c.nc);
        d.read_constants();
        int line = 1;
        auto set = [&](const char* b, const char* key, const char* v) { d.set(b, key, v, line++); };
        for (const char* b : {"bunch", "bunch2"}) {
            set(b, "species", b[5] ? "pion-" : "pion+"); set(b, "charge", "1 pC"); set(b, "gamma", "5");
            set(b, "sigma_x", "5 um"); set(b, "sigma_z", "5 um");
        }
        set("bunch2", "decay_products", "false");
        c.parse_species(d);
        c.parse_bunches(d);
        const bool ok = c.bunches.size() == 4 && c.bunches[0].daughter == 2 && c.bunches[1].daughter == -1 && c.bunches[2].product &&
                        c.bunches[2].name == "bunch_mu" && c.bunches[2].q == 1;
        check(ok, "deck: pion+ bunch gets the product bunch bunch_mu; decay_products = false: none", double(c.bunches.size()), 4, 0);
        close("deck: product bunch, muon lifetime [s]", c.bunches.size() == 4 ? c.bunches[2].lifetime * c.Tu : 0, 2.1969811e-6, 1e-12);
    }
}

// 37. Muon decay with products: mu -> e nu nu, one muon macroparticle becomes one electron (positron) macroparticle.
//     In the muon rest frame the electron energy is E* = x m_mu c^2 / 2 with the Michel spectrum
//     dN/dx = 2 x^2 (3 - 2 x) (cumulative 2 x^3 - x^4, mean 7/10: <E*> = 7/20 m_mu c^2 = 36.98 MeV), isotropic
//     (unpolarized muons). Electrons that the push in z cannot follow (v_z < 0.3 c) are removed and counted.
//     (a) the sampling: x against 2 x^3 - x^4 (Kolmogorov-Smirnov), <E*>, isotropy;
//     (b) monoenergetic collinear muons (gamma = 5, c tau = 500, no fields): the lab energies of the electrons
//         against the boosted Michel distribution (quadrature over x and the direction, with the cut v_z > 0.3 c),
//         the removed fraction against the same quadrature and against (1 - beta)(1 + v) / (2 (1 - v beta)) of
//         massless electrons, the number of electrons on 10 planes, muons + electrons + removed = N_0, the charge;
//     (c) the chain pi -> mu -> e (gamma_pi = 3, c tau_pi = 500, c tau_mu = 800): pions against exp(-z / L_pi), muons
//         against the integral over the decay point and the muon direction, electrons + removed = the rest;
//     (d) deck: a muon bunch gets <name>_electron, a pion bunch <name>_muon+ and <name>_muon+_positron.
void test_species_muon_decay() {
    const double M = PION_MEV / MEC2_MEV, m = MUON_MEV / MEC2_MEV, xm = 0.5 * m;
    {
        const int n = 400000;
        std::vector<double> X(n);
        double sx = 0, c1 = 0, c2 = 0;
        for (int i = 0; i < n; ++i) {
            X[i] = michel_x(decay_uniform(11 ^ DECAY_KEY_X, i));
            sx += X[i];
            double ux = 0, uy = 0, uz = 0;
            decay_two_body(1.0, 11, i, ux, uy, uz);              // parent at rest: the direction itself
            c1 += uz; c2 += uz * uz;
        }
        std::sort(X.begin(), X.end());
        double ks = 0;
        for (int i = 0; i < n; ++i) {
            const double F = X[i] * X[i] * X[i] * (2 - X[i]);
            ks = std::max(ks, std::max(std::fabs(F - double(i) / n), std::fabs(double(i + 1) / n - F)));
        }
        check(ks * std::sqrt(double(n)) < 1.95, "mu -> e: Michel spectrum 2 x^2 (3 - 2 x), Kolmogorov-Smirnov D sqrt(n) (0.1 %: 1.95)", ks * std::sqrt(double(n)), 0, 1.95);
        const double sig = std::sqrt((8.0 / 15 - 0.49) / n);
        check(std::fabs(sx / n - 0.7) < 4 * sig, "mu -> e: mean electron energy in the rest frame [MeV] (7/20 m_mu = 36.98)", sx / n * 0.5 * MUON_MEV, 0.35 * MUON_MEV, 4 * sig / 0.7);
        check(std::fabs(c1 / n) < 4 / std::sqrt(3.0 * n), "mu -> e: isotropic, <cos theta> = 0", c1 / n, 0, 4 / std::sqrt(3.0 * n));
        close("mu -> e: isotropic, <cos^2 theta> = 1/3", c2 / n, 1.0 / 3, 0.01);
    }
    const double vth = 0.3, Lw = 40000;
    {   // (b)
        const double g = 5, u = std::sqrt(g * g - 1), beta = u / g, ctau = 500, Ld = u * ctau;
        // reference: distribution of the lab energy of the followed electrons, and the removed fraction
        const int nq = 2000, nb = 4000;
        const double emax = (g + u) * xm * 1.0001;
        std::vector<double> H(nb + 1, 0.0);
        double fdrop = 0;
        for (int i = 0; i < nq; ++i) {
            const double x = (i + 0.5) / nq, wx = 2 * x * x * (3 - 2 * x) / nq, es = std::max(x * xm, 1.0), ps = std::sqrt(es * es - 1);
            for (int j = 0; j < nq; ++j) {
                const double c = -1 + (j + 0.5) * 2.0 / nq, E = g * es + u * ps * c, pz = g * ps * c + u * es;
                if (pz < vth * E) fdrop += wx / nq;
                else H[std::min(nb - 1, int((E - 1) / (emax - 1) * nb)) + 1] += wx / nq;
            }
        }
        for (int k = 1; k <= nb; ++k) H[k] += H[k - 1];
        Config c = base(4, 4, 8, 4000, 4000, Lw);
        c.move_x = c.move_y = false; c.dz = Ld / 5; c.dz_push = Ld / 5; c.z_end = 2 * Ld; c.self_fields = false;
        Config::Bunch b, d;
        b.q = -1; b.mass = m; b.lifetime = ctau; b.gamma = g; b.daughter = 1; b.michel = true;
        b.charge = 1e-15; b.nmacro = 200000; b.sigx = b.sigy = 1; b.sigz = 3; b.zeta_center = Lw - 500; b.seed = 5;
        d.name = "electrons"; d.q = -1; d.mass = 1; d.gamma = g * 0.35 * m; d.product = true; d.seed = 99;
        c.bunches = {b, d};
        Simulation sim(c, comm);
        sim.init();
        double worst = 0, bal = 0, dq = 0, n0 = 0, q0 = 0, ndrop = 0, nel = 0;
        std::vector<Particle> last;
        for (int k = 0; k <= 10; ++k) {
            double v[3] = {0, 0, 0};                   // muons, electrons, sum(w q)
            const std::vector<Particle> P = sim.host_particles();
            for (const auto& p : P) if (p.alive == 1) { v[p.sp == 0 ? 0 : 1] += 1; v[2] += p.w * p.q; }
            comm.allreduce_sum(v, 3);
            const std::vector<double> dr = sim.decay_dropped();
            if (k == 0) { n0 = v[0]; q0 = v[2]; }
            const double th = (1 - std::exp(-sim.s / Ld)) * (1 - fdrop);
            if (k > 0) worst = std::max(worst, std::fabs(v[1] / n0 - th) / std::sqrt(th * (1 - th) / n0));
            bal += std::fabs(v[0] + v[1] + dr[0] - n0);
            dq = std::max(dq, std::fabs((v[2] + dr[1]) / q0 - 1));
            if (k == 10) { last = P; ndrop = dr[0]; nel = v[1]; }
            if (k < 10) sim.step();
        }
        check(n0 == 200000, "mu -> e: all muons loaded", n0, 200000, 0);
        check(worst < 4, "mu -> e: electrons on 10 planes = N0 (1 - exp(-z/L)) (1 - f_removed) [sigma]", worst, 0, 4);
        check(bal == 0, "mu -> e: muons + electrons + removed = N0 on every plane (no breeding)", bal, 0, 0);
        check(dq < 1e-12, "mu -> e: charge of the particles + removed charge unchanged", dq, 0, 1e-12);
        const double nd = nel + ndrop, sd = std::sqrt(fdrop * (1 - fdrop) / nd);
        check(std::fabs(ndrop / nd - fdrop) < 4 * sd, "mu -> e, gamma = 5: removed fraction (v_z < 0.3 c) against the quadrature", ndrop / nd, fdrop, 4 * sd);
        close("mu -> e, gamma = 5: removed fraction against (1 - beta)(1 + v) / (2 (1 - v beta))", ndrop / nd, (1 - beta) * (1 + vth) / (2 * (1 - vth * beta)), 0.1);
        std::vector<double> E;
        double bad = 0, vzmin = 1;
        for (const auto& p : last) {
            if (p.alive != 1 || p.sp == 0) continue;
            const double gg = std::sqrt(1 + p.px * p.px + p.py * p.py + p.pz * p.pz);
            E.push_back(gg); vzmin = std::min(vzmin, p.pz / gg);
            if (p.sp != -1 || p.qm != -1 || p.q != -1) bad += 1;
        }
        std::sort(E.begin(), E.end());
        const double n = double(E.size());
        double ks = 0, em = 0;
        for (size_t i = 0; i < E.size(); ++i) {
            const double t = std::min(double(nb) - 1e-9, std::max(0.0, (E[i] - 1) / (emax - 1) * nb));
            const int kk = int(t);
            const double F = (H[kk] + (t - kk) * (H[kk + 1] - H[kk])) / H[nb];
            ks = std::max(ks, std::max(std::fabs(F - i / n), std::fabs((i + 1) / n - F)));
            em += E[i] / n;
        }
        check(bad == 0 && vzmin >= vth, "mu -> e: every electron has q/m = -1 and v_z >= 0.3 c", bad, 0, 0);
        check(ks * std::sqrt(n) < 1.95, "mu -> e, gamma = 5: lab energy spectrum = boosted Michel, K-S D sqrt(n) (0.1 %: 1.95)", ks * std::sqrt(n), 0, 1.95);
        info("mu -> e, gamma = 5: mean lab energy of the followed electrons [MeV]", em * MEC2_MEV, "all electrons: gamma * 36.98 = 184.9");
        for (double gg : {2.0, 3.0, 10.0, 30.0, 100.0})
            for (double v : {0.3, 0.8}) {
                const double bb = std::sqrt(1 - 1 / (gg * gg));
                info(strf("mu -> e: removed fraction for gamma_mu = %g, v_z < %g c", gg, v), (1 - bb) * (1 + v) / (2 * (1 - v * bb)), "massless electrons");
            }
    }
    {   // (c)
        const double g = 3, u = std::sqrt(g * g - 1), ctpi = 500, Lpi = u * ctpi, ctmu = 800;
        const double ps = (M * M - m * m) / (2 * M * m), es = (M * M + m * m) / (2 * M * m);
        Config c = base(4, 4, 8, 4000, 4000, Lw);
        c.move_x = c.move_y = false; c.dz = Lpi / 5; c.dz_push = Lpi / 5; c.z_end = 2 * Lpi; c.self_fields = false;
        Config::Bunch b, d, e;
        b.q = 1; b.mass = M; b.lifetime = ctpi; b.gamma = g; b.daughter = 1;
        b.charge = 1e-15; b.nmacro = 200000; b.sigx = b.sigy = 1; b.sigz = 3; b.zeta_center = Lw - 500; b.seed = 3;
        d.name = "muons"; d.q = 1; d.mass = m; d.lifetime = ctmu; d.gamma = g * es; d.product = true; d.seed = 1234;
        d.daughter = 2; d.michel = true;
        e.name = "positrons"; e.q = 1; e.mass = 1; e.gamma = 100; e.product = true; e.seed = 77;
        c.bunches = {b, d, e};
        Simulation sim(c, comm);
        sim.init();
        double wpi = 0, wmu = 0, bal = 0, dq = 0, n0 = 0, q0 = 0, ne = 0, nr = 0;
        for (int k = 0; k <= 10; ++k) {
            double v[4] = {0, 0, 0, 0};                // pions, muons, positrons, sum(w q)
            for (const auto& p : sim.host_particles()) if (p.alive == 1) { v[-p.sp] += 1; v[3] += p.w * p.q; }
            comm.allreduce_sum(v, 4);
            const std::vector<double> dr = sim.decay_dropped();
            if (k == 0) { n0 = v[0]; q0 = v[3]; }
            double tmu = 0;
            const int nz = 400, nc = 200;
            for (int i = 0; i < nz; ++i) {
                const double zp = (i + 0.5) * sim.s / nz;
                double a = 0;
                for (int j = 0; j < nc; ++j) a += std::exp(-(sim.s - zp) / (ctmu * (g * ps * (-1 + (j + 0.5) * 2.0 / nc) + u * es)));
                tmu += std::exp(-zp / Lpi) / Lpi * a / nc * sim.s / nz;
            }
            const double tpi = std::exp(-sim.s / Lpi);
            if (k > 0) {
                wpi = std::max(wpi, std::fabs(v[0] / n0 - tpi) / std::sqrt(tpi * (1 - tpi) / n0));
                wmu = std::max(wmu, std::fabs(v[1] / n0 - tmu) / std::sqrt(tmu * (1 - tmu) / n0));
            }
            bal += std::fabs(v[0] + v[1] + v[2] + dr[0] - n0);
            dq = std::max(dq, std::fabs((v[3] + dr[1]) / q0 - 1));
            if (k == 10) { ne = v[2]; nr = dr[0]; }
            if (k < 10) sim.step();
        }
        check(wpi < 4, "pi -> mu -> e: pions on 10 planes = N0 exp(-z/L_pi) [sigma]", wpi, 0, 4);
        check(wmu < 4, "pi -> mu -> e: muons on 10 planes against the integral over the decay point [sigma]", wmu, 0, 4);
        check(bal == 0, "pi -> mu -> e: pions + muons + positrons + removed = N0 on every plane", bal, 0, 0);
        check(dq < 1e-12, "pi -> mu -> e: charge of the particles + removed charge unchanged", dq, 0, 1e-12);
        info("pi -> mu -> e: positrons followed at 2 L_pi (of 200000)", ne, "the third population");
        info("pi -> mu -> e: positrons removed as too slow (of 200000)", nr, "v_z < 0.3 c at the decay");
    }
    {   // (d)
        Config c = base(16, 16, 33, 100, 100, 64);
        Deck d;
        d.set_code_units(c.Lu, c.Tu, c.nc);
        d.read_constants();
        int line = 1;
        auto set = [&](const char* b, const char* key, const char* v) { d.set(b, key, v, line++); };
        for (const char* b : {"bunch", "bunch2", "bunch3"}) {
            set(b, "species", b[5] == '2' ? "pion+" : "muon-"); set(b, "charge", "1 pC"); set(b, "gamma", "5");
            set(b, "sigma_x", "5 um"); set(b, "sigma_z", "5 um");
        }
        set("bunch3", "decay_products", "false");
        set("bunch2", "product_lifetime", "3 ns");
        // the family convention: particle.mass and particle.charge instead of species
        set("bunch4", "particle.mass", "3.727379 GeV/c^2"); set("bunch4", "particle.charge", "2"); set("bunch4", "charge", "1 pC");
        set("bunch4", "gamma", "5"); set("bunch4", "sigma_x", "5 um"); set("bunch4", "sigma_z", "5 um"); set("bunch4", "lifetime", "1 ns");
        set("bunch5", "particle.mass", "1 m_mu"); set("bunch5", "particle.charge", "-1"); set("bunch5", "charge", "1 pC");
        set("bunch5", "gamma", "5"); set("bunch5", "sigma_x", "5 um"); set("bunch5", "sigma_z", "5 um"); set("bunch5", "decay", "off");
        c.parse_species(d);
        c.parse_bunches(d);
        const auto& B = c.bunches;
        close("deck: particle.mass = 3.727379 GeV/c^2 [m_e]", B[3].mass, 3727.379 / MEC2_MEV, 1e-9);
        check(B[3].q == 2 && B[3].charge == 1e-12, "deck: particle.charge = 2 (one particle, in e); charge = 1 pC (the bunch)", B[3].q, 2, 0);
        close("deck: lifetime = 1 ns with particle.mass [s]", B[3].lifetime * c.Tu, 1e-9, 1e-12);
        close("deck: particle.mass = 1 m_mu is the muon [m_e]", B[4].mass, MUON_MEV / MEC2_MEV, 1e-8);
        check(B[4].species == "muon-" && B[4].lifetime == 0, "deck: particle.mass = 1 m_mu, particle.charge = -1: muon-; decay = off", B[4].lifetime, 0, 0);
        close("deck: product_lifetime = 3 ns for the muons of the pion bunch [s]", B.size() == 8 ? B[6].lifetime * c.Tu : 0, 3e-9, 1e-12);
        {
            Config c2 = base(16, 16, 33, 100, 100, 64);
            Deck d2 = d;
            d2.set("bunch4", "species", "proton", 999);
            bool thrown = false;
            try { c2.parse_species(d2); c2.parse_bunches(d2); } catch (const std::exception&) { thrown = true; }
            check(thrown, "deck: species together with particle.mass is an error", thrown, 1, 0);
        }
        const bool ok = B.size() == 8 && B[0].daughter == 5 && B[0].michel && B[5].name == "bunch_e" && B[5].q == -1 && B[5].mass == 1 &&
                        B[1].daughter == 6 && B[6].name == "bunch2_mu" && B[6].daughter == 7 && B[6].michel &&
                        B[7].name == "bunch2_mu_e" && B[7].q == 1 && B[7].lifetime == 0 && B[2].daughter == -1 && B[3].daughter == -1 && B[4].daughter == -1;
        check(ok, "deck: muon- -> bunch_e; pion+ -> bunch2_mu -> bunch2_mu_e; decay_products = false: none", double(B.size()), 8, 0);
    }
}
