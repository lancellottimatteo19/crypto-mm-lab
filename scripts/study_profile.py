"""Where does the pipeline spend its time? python scripts/study_profile.py <data> <out_folder>

Builds every feature group for 2 hours of dev data WITHOUT the cache (so everything is
really computed), runs the online ridge on the result, and writes cProfile tables to
<out_folder>/profile.txt and a short summary to <out_folder>/results.md.
"""
import cProfile
import io as sio
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from raven import feature_lib as fl  # noqa: E402
from raven.online import rls_predict  # noqa: E402

START, END = "2026-12-02 10:00", "2026-12-02 12:00"


def main(data, out, start=START, end=END):
    out = Path(out)
    cols = sorted({c for g in fl.BLOCK_GROUPS.values() for c in g.columns
                   if g.name not in ("base", "latency_targets")})
    cols += ["basis_dev_5m", "basis_z_30m", "basis_emaz_30m", "s_ret_60s"]
    times, counts = {}, {}

    def log(msg):
        print(msg, flush=True)
        if "computed in" in msg:
            name = msg.split()[0]
            times[name] = times.get(name, 0) + float(msg.split("computed in")[1].split()[0])
            counts[name] = counts.get(name, 0) + 1

    prof = cProfile.Profile()
    t0 = time.perf_counter()
    prof.enable()
    table = fl.build_table(data, start, end, cols, cache_dir=None, log=log)
    t1 = time.perf_counter()
    inputs = ["s_qi", "p_qi", "basis_dev_5m", "basis_z_30m"]
    ok = table[inputs + ["y_5"]].notna().all(axis=1).to_numpy()
    rls_predict(table[inputs].fillna(0).to_numpy(), table["y_5"].fillna(0).to_numpy(), ok, 5, 14400, warmup=600)
    t2 = time.perf_counter()
    prof.disable()

    buf = sio.StringIO()
    st = pstats.Stats(prof, stream=buf)
    buf.write("=== by cumulative time ===\n")
    st.sort_stats("cumulative").print_stats(35)
    buf.write("\n=== by own time ===\n")
    st.sort_stats("tottime").print_stats(25)
    (out / "profile.txt").write_text(buf.getvalue(), encoding="utf-8")

    hours = max(counts.values())                    # hour blocks per group (incl. history)
    lines = [f"# Profile: dev data {start} to {end} UTC, no cache\n",
             f"Feature table: {t1 - t0:.1f} s ({hours} hour blocks incl. history). "
             f"Online ridge on {len(table)} s: {t2 - t1:.2f} s.\n",
             "| group | seconds (all hours) | per hour |", "|---|---|---|"]
    lines += [f"| {k} | {v:.1f} | {v / hours:.1f} |" for k, v in sorted(times.items(), key=lambda x: -x[1])]
    lines.append("\nFull cProfile tables in profile.txt.")
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:])
