#!/bin/sh
# MPI check: the decomposition along zeta must reproduce the single-rank run. tests/mpi.deck (Fourier y) and
# tests/mpi_freehand_y.deck have the laser, a dense bunch with Fawley noise, the sponge, the moving transverse
# window and a free-hand zeta grid; particles cross the block edges; tests/mpi_plasma.deck (at the end) the
# streaming plasma with ions and ionization. Usage: sh tests/mpi.sh [binary]
# (default build-mpi/gempic3d); extra mpirun flags in MPIRUN_FLAGS.
set -e
BIN=${1:-build-mpi/gempic3d}
FLAGS=${MPIRUN_FLAGS:---oversubscribe}
fail=0
for DECK in $(dirname "$0")/mpi.deck $(dirname "$0")/mpi_freehand_y.deck; do
echo "$(basename "$DECK"):"
OUT=$(mktemp -d)
"$BIN" "$DECK" output.dir="$OUT/np1" > "$OUT/np1.log"
for P in 2 3 4; do
  for LASER in true false; do
    mpirun $FLAGS -np $P "$BIN" "$DECK" output.dir="$OUT/np$P$LASER" laser.enabled=$LASER > "$OUT/np$P$LASER.log"
    [ "$LASER" = true ] || "$BIN" "$DECK" output.dir="$OUT/np1false" laser.enabled=false > /dev/null
    REF="$OUT/np1"; [ "$LASER" = true ] || REF="$OUT/np1false"
    python3 - "$REF/diag.txt" "$OUT/np$P$LASER/diag.txt" $P $LASER << 'PY' || fail=1
import sys, numpy as np
r = np.loadtxt(sys.argv[1]); x = np.loadtxt(sys.argv[2])
ok = r.shape == x.shape
d = np.abs(x - r) / (np.abs(r) + 1e-300) if ok else np.array([np.inf])
if ok: d[:, 0:3] = 0
print("mpi: %s ranks, laser %-5s  max relative difference to 1 rank %.1e  %s" % (sys.argv[3], sys.argv[4], d.max(), "PASS" if d.max() < 1e-9 else "FAIL"))
sys.exit(0 if d.max() < 1e-9 else 1)
PY
  done
done
rm -rf "$OUT"
done
# plasma (tests/mpi_plasma.deck): streaming electrons, mobile ions, field ionization, trapping and two bunches
# cross the block edges; diag.txt and ionization.txt must agree in every printed digit, the axis lineouts to
# float rounding (the order of the current sums differs)
DECK=$(dirname "$0")/mpi_plasma.deck
echo "$(basename "$DECK"):"
OUT=$(mktemp -d)
"$BIN" "$DECK" output.dir="$OUT/np1" > "$OUT/np1.log"
for P in 2 3 4; do
  mpirun $FLAGS -np $P "$BIN" "$DECK" output.dir="$OUT/np$P" > "$OUT/np$P.log"
  python3 - "$OUT/np1" "$OUT/np$P" $P << 'PY' || fail=1
import sys, glob, os, numpy as np
a, b, P = sys.argv[1], sys.argv[2], sys.argv[3]
r = np.loadtxt(a + "/diag.txt"); x = np.loadtxt(b + "/diag.txt")
d = np.abs(x - r) / (np.abs(r) + 1e-300) if r.shape == x.shape else np.array([np.inf])
w = 0.0
for f in glob.glob(a + "/axis_*.txt"):
    A = np.loadtxt(f); B = np.loadtxt(b + "/" + os.path.basename(f))
    w = max(w, (np.abs(A - B).max(axis=0) / (np.abs(A).max(axis=0) + 1e-300))[1:].max())
ia = [l.split()[3:] for l in open(a + "/ionization.txt") if l[0] != "#"]
ib = [l.split()[3:] for l in open(b + "/ionization.txt") if l[0] != "#"]
ok = d.max() < 1e-9 and w < 1e-5 and ia == ib
print("mpi plasma: %s ranks  diag %.1e, axis %.1e, ionization.txt %s  %s" % (P, d.max(), w, "equal" if ia == ib else "differs", "PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
done
rm -rf "$OUT"
# other particle species with decay (tests/mpi_species.deck): the particle numbers of diag.txt and bunches.txt (the surviving particles of
# every bunch) must agree with one rank, the axis lineouts to float rounding
DECK=$(dirname "$0")/mpi_species.deck
echo "$(basename "$DECK"):"
OUT=$(mktemp -d)
"$BIN" "$DECK" output.dir="$OUT/np1" > "$OUT/np1.log"
for P in 2 3 4; do
  mpirun $FLAGS -np $P "$BIN" "$DECK" output.dir="$OUT/np$P" > "$OUT/np$P.log"
  python3 - "$OUT/np1" "$OUT/np$P" $P << 'PY' || fail=1
import sys, glob, os, numpy as np
a, b, P = sys.argv[1], sys.argv[2], sys.argv[3]
r = np.loadtxt(a + "/diag.txt"); x = np.loadtxt(b + "/diag.txt")
d = np.abs(x - r) / (np.abs(r) + 1e-300) if r.shape == x.shape else np.array([np.inf])
w = 0.0
for f in glob.glob(a + "/axis_*.txt"):
    A = np.loadtxt(f); B = np.loadtxt(b + "/" + os.path.basename(f))
    w = max(w, (np.abs(A - B).max(axis=0) / (np.abs(A).max(axis=0) + 1e-300))[1:].max())
rows = lambda p: [l.split() for l in open(p + "/bunches.txt") if l[0] != "#"]
ra, rb = rows(a), rows(b)
same_n = len(ra) == len(rb) and all(u[2:4] == v[2:4] for u, v in zip(ra, rb))
q = max(abs(float(u[k]) - float(v[k])) / (abs(float(u[k])) + 1e-2) for u, v in zip(ra, rb) for k in range(4, len(u))) if same_n else np.inf
last = {u[2]: u[3] for u in ra}
dec = lambda p: [l.split() for l in open(p + "/decay.txt") if l[0] != "#"]
da, db = dec(a), dec(b)
same_d = len(da) == len(db) and all(u[2] == v[2] and abs(float(u[3]) - float(v[3])) <= 1e-9 * abs(float(u[3])) for u, v in zip(da, db))
# diag.txt: particle numbers (columns 2, 19) exact; the other columns to the accuracy of the plasma fields between
# rank counts (axis: 3e-7): <px>, <py> start at zero and are made by these fields alone
ok = d[:, [2, 19]].max() == 0 and d.max() < 1e-5 and w < 1e-5 and same_n and q < 1e-6 and same_d
print("mpi species: %s ranks  diag %.1e, axis %.1e, bunches.txt particle numbers %s (moments %.1e); left: %s; decay.txt %s (%s slow products removed)  %s" % (P, d.max(), w, "equal" if same_n else "differ", q, ", ".join("%s %s" % kv for kv in last.items()), "equal" if same_d else "differs", da[-1][2], "PASS" if ok else "FAIL"))
sys.exit(0 if ok else 1)
PY
done
rm -rf "$OUT"
[ $fail = 0 ] && echo "MPI: ALL PASSED" || { echo "MPI: FAILED"; exit 1; }
