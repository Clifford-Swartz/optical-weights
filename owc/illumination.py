"""First-pass source radiometry and balanced-homodyne exposure budget.

This is NOT a broadband/angular wave-optics simulation or a hardware gate.
The saved monochromatic, ideal-device error is held fixed. Spatial selection
accepts at most one mode and one polarization. Sunlight signal and LO are split
from that SAME selected mode; no external laser LO is assumed.

Source plane: after collection, spectral/spatial/polarization filtering, before
signal/reference splitting. Signal-arm transmission includes input modulation.
Detector QE is applied once to both arms. The laser comparison is power at this
same source plane, not wall-plug power.

For mean detected signal photons ns and reference photons nl per output:
  relative MSE = e0^2 + g*(ns+nl+2*r^2)/(4*q*ns*nl*V^2)
                 + g/(bandwidth_hz*exposure_s) [thermal source only].
q = eta_signal/eta, g = mean||gain*y||^2/mean||target||^2.
r is electron RMS read noise per detector port per exposure (NOT NoiseConfig's
sqrt-photon read_noise). V is scalar mutual coherence visibility, not a model of
wavelength-dependent matrix error. Main curves use V=1, matched paths.

Thermal term is the long-exposure, rectangular-frequency-band approximation
for common source intensity fluctuations, without a normalization monitor.
No clipping/ADC/dark current/fabrication drift/source tracking errors are added.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

H = 6.62607015e-34
C = 299792458.0
KB = 1.380649e-23
SUN_T = 5778.0
SUN_RADIUS_RAD = math.radians(0.2666)
SUN_OMEGA_SR = math.pi * SUN_RADIUS_RAD**2

SOURCES = [
    ("Sunlight interferometry experiment", "https://imaging.cs.cmu.edu/sunlight_interferometry/"),
    ("ASTM G173 reference spectra (conditions, direct vs global)", "https://www.nlr.gov/grid/solar-resource/spectra-am1.5"),
]


def positive(name, value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def fraction(name, value):
    positive(name, value)
    if value > 1:
        raise ValueError(f"{name} must be <= 1")
    return value


def blackbody_radiance(wavelength_m, temperature_k=SUN_T):
    """Both-polarization spectral radiance, W m^-2 sr^-1 m^-1."""
    positive("wavelength", wavelength_m)
    positive("temperature", temperature_k)
    return 2 * H * C**2 / (wavelength_m**5 * math.expm1(H*C/(wavelength_m*KB*temperature_k)))


def frequency_bandwidth(wavelength_m, bandwidth_nm):
    """Frequency width corresponding to a symmetric wavelength interval."""
    positive("wavelength", wavelength_m)
    half = positive("bandwidth_nm", bandwidth_nm) * 1e-9 / 2
    if half >= wavelength_m:
        raise ValueError("bandwidth extends to nonpositive wavelength")
    return C / (wavelength_m-half) - C / (wavelength_m+half)


def sunlight_budget(wavelength_m, bandwidth_nm, collector_diameter_m,
                    atmosphere=1.0, optics=1.0, coupling=1.0):
    """Uniform solar disk, narrow top-hat band, one polarization and spatial mode.

    eta of the optical computer is NOT included here. Radiance conservation caps
    accepted etendue at lambda^2; a larger collector cannot exceed this single-
    mode bound. This geometric min() is an optimistic acceptance approximation,
    not an exact diffraction-limited fiber-coupling calculation.
    """
    positive("collector_diameter", collector_diameter_m)
    frequency_bandwidth(wavelength_m, bandwidth_nm)
    for name, value in (("atmosphere", atmosphere), ("optics", optics), ("coupling", coupling)):
        fraction(name, value)
    area = math.pi * collector_diameter_m**2 / 4
    available_etendue = area * SUN_OMEGA_SR
    accepted = min(available_etendue, wavelength_m**2)
    radiance = blackbody_radiance(wavelength_m)
    band_m = bandwidth_nm * 1e-9
    return dict(
        collected_band_w=area*SUN_OMEGA_SR*radiance*band_m*atmosphere,
        selected_mode_ideal_w=0.5*radiance*band_m*accepted,
        usable_w=0.5*radiance*band_m*accepted*atmosphere*optics*coupling,
        accepted_etendue_m2_sr=accepted,
        available_etendue_m2_sr=available_etendue,
        spatial_mode_capacity=available_etendue/wavelength_m**2,
        single_mode_saturation_diameter_m=2*wavelength_m/math.sqrt(math.pi*SUN_OMEGA_SR),
    )


def visibility(wavelength_m, bandwidth_nm, mismatch_m):
    """|sinc(Delta_nu * OPD/c)|, approximately rectangular frequency spectrum."""
    if not math.isfinite(mismatch_m):
        raise ValueError("path mismatch must be finite")
    return float(abs(np.sinc(frequency_bandwidth(wavelength_m, bandwidth_nm)*mismatch_m/C)))


def opd_for_visibility(wavelength_m, bandwidth_nm, minimum=0.99):
    """First-lobe positive OPD at the requested visibility."""
    from scipy.optimize import brentq
    if not 0 < minimum < 1:
        raise ValueError("visibility target must lie between 0 and 1")
    x = brentq(lambda z: np.sinc(z)-minimum, 0, 1)
    return float(x*C/frequency_bandwidth(wavelength_m, bandwidth_nm))


@dataclass(frozen=True)
class Readout:
    outputs: int
    eta: float
    eta_signal: float
    ideal_error: float
    output_energy_ratio: float
    qe: float = 0.7
    signal_transmission: float = 0.5
    reference_transmission: float = 0.8
    read_electrons: float = 0.0
    signal_fraction: float | None = None

    def __post_init__(self):
        if not isinstance(self.outputs, int) or self.outputs <= 0:
            raise ValueError("outputs must be a positive integer")
        for k in ("eta", "eta_signal", "qe", "signal_transmission", "reference_transmission"):
            fraction(k, getattr(self, k))
        if self.eta_signal > self.eta:
            raise ValueError("eta_signal cannot exceed eta")
        for k in ("ideal_error", "read_electrons"):
            if not math.isfinite(getattr(self, k)) or getattr(self, k) < 0:
                raise ValueError(f"{k} must be finite and nonnegative")
        positive("output_energy_ratio", self.output_energy_ratio)
        if self.signal_fraction is not None and not 0 < self.signal_fraction < 1:
            raise ValueError("signal_fraction must lie between 0 and 1")

    @property
    def split(self):
        # Minimizes the shot-noise coefficient at matched visibility.
        a = self.eta*self.signal_transmission
        b = self.reference_transmission
        return self.signal_fraction if self.signal_fraction is not None else math.sqrt(b)/(math.sqrt(a)+math.sqrt(b))

    def rates(self, source_w, wavelength_m):
        positive("source_w", source_w)
        positive("wavelength", wavelength_m)
        rate = source_w/(H*C/wavelength_m)*self.qe/self.outputs
        return (rate*self.split*self.signal_transmission*self.eta,
                rate*(1-self.split)*self.reference_transmission)

    def noise_coefficients(self, source_w, wavelength_m, bandwidth_hz=None, coherence=1.0):
        """Relative MSE = ideal_error^2 + A/t + B/t^2."""
        fraction("coherence", coherence)
        ns, nl = self.rates(source_w, wavelength_m)
        q = self.eta_signal/self.eta
        k = self.output_energy_ratio/(4*q*coherence**2)
        a = k*(1/ns+1/nl)
        b = k*2*self.read_electrons**2/(ns*nl)
        if bandwidth_hz is not None:
            a += self.output_energy_ratio/positive("bandwidth_hz", bandwidth_hz)
        return a, b

    def error(self, source_w, wavelength_m, exposure_s, bandwidth_hz=None, coherence=1.0):
        t = np.asarray(exposure_s, dtype=float)
        if np.any(~np.isfinite(t)) or np.any(t <= 0):
            raise ValueError("exposure must be finite and positive")
        a, b = self.noise_coefficients(source_w, wavelength_m, bandwidth_hz, coherence)
        return np.sqrt(self.ideal_error**2+a/t+b/t**2)

    def time_to_target(self, source_w, wavelength_m, target, bandwidth_hz=None):
        positive("target", target)
        room = target**2-self.ideal_error**2
        if room <= 0:
            return None  # an exposure cannot remove deterministic matrix error
        a, b = self.noise_coefficients(source_w, wavelength_m, bandwidth_hz)
        return (a+math.sqrt(a*a+4*room*b))/(2*room)


def calibration(run_dir, root):
    """Recompute from existing CPU caches; no download, compile, or GPU job."""
    import torch
    torch.set_num_threads(2)
    run_dir, root = Path(run_dir), Path(root)
    metrics = json.loads((run_dir/"metrics.json").read_text())
    if metrics["gain"] != "global" or metrics["encoding"] != "signed" or metrics["n_tiles"] != 1:
        raise ValueError("first-pass calibration supports global-gain signed untiled runs")
    x_path = root/metrics["matrix_meta"]["act"]["eval_cache"]
    meta = metrics["matrix_meta"]
    w_path = root/"data"/"matrices"/meta["source"]/f"L{meta['layer']}_{meta['name']}.pt"
    x_blob = torch.load(x_path, map_location="cpu", weights_only=False)
    w_blob = torch.load(w_path, map_location="cpu", weights_only=False)
    x = x_blob["X"].double()
    w = (w_blob["W"] if isinstance(w_blob, dict) else w_blob).double()
    c = torch.from_numpy(np.load(run_dir/"C_opt.npy")).to(torch.complex128)
    real, imag = x@c.real.T, x@c.imag.T
    target = x@w.T
    gain = float((real*target).sum()/real.square().sum())
    denominator = float(target.square().sum())
    input_energy = float(x.square().sum())
    values = dict(
        outputs=int(w.shape[0]),
        eta=float((real.square()+imag.square()).sum())/input_energy,
        eta_signal=float(real.square().sum())/input_energy,
        ideal_error=float((gain*real-target).square().sum()/denominator)**0.5,
        output_energy_ratio=gain**2*float(real.square().sum())/denominator,
    )
    paths = [run_dir/"metrics.json", run_dir/"C_opt.npy", x_path, w_path]
    provenance = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return values, metrics, provenance


def generate(run_dir, output, root=".", atmosphere=0.5, optics=0.5, coupling=0.5,
             collector_diameter_m=0.1, laser_w=1e-3, read_electrons=3.0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values, metrics, provenance = calibration(run_dir, root)
    base = Readout(**values)
    realistic_readout = Readout(**values, read_electrons=read_electrons)
    wavelength_m = 940e-9
    target = metrics["int4_rtn_act"]
    bands = [1.0, 0.1, 0.01]
    cases = []
    for bw in bands:
        budget = sunlight_budget(wavelength_m, bw, collector_diameter_m, atmosphere, optics, coupling)
        for readout in (base, realistic_readout):
            cases.append(dict(
                label=f"Sun {bw:g} nm; read {readout.read_electrons:g} e-",
                source="sunlight", bandwidth_nm=bw, source_w=budget["usable_w"],
                read_electrons=readout.read_electrons,
                target_time_s=readout.time_to_target(budget["usable_w"], wavelength_m, target,
                                                   frequency_bandwidth(wavelength_m, bw)),
                **budget,
            ))
    for readout in (base, realistic_readout):
        cases.append(dict(label=f"Laser {laser_w*1e3:g} mW; read {readout.read_electrons:g} e-",
                          source="laser", bandwidth_nm=None, source_w=laser_w,
                          read_electrons=readout.read_electrons,
                          target_time_s=readout.time_to_target(laser_w, wavelength_m, target)))

    geometry = []
    for pitch_um in [7.52, 25, 50, 100]:
        pitch = pitch_um*1e-6
        gap = metrics["P"]*pitch**2/wavelength_m
        geometry.append(dict(pitch_um=pitch_um, plate_width_mm=metrics["P"]*pitch*1e3,
                             unit_gap_m=gap, total_free_path_m=(metrics["K"]+1)*gap))
    mismatch = [dict(bandwidth_nm=bw, opd_99_mm=opd_for_visibility(wavelength_m,bw)*1e3,
                     visibility_at_1mm=visibility(wavelength_m,bw,1e-3)) for bw in bands]
    exposures = np.geomspace(1e-8, 1e3, 300)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for case in cases:
        readout = base if case["read_electrons"] == 0 else realistic_readout
        bandwidth = None if case["source"] == "laser" else frequency_bandwidth(wavelength_m,case["bandwidth_nm"])
        errors = readout.error(case["source_w"],wavelength_m,exposures,bandwidth)
        for t, e in zip(exposures, errors):
            ns, nl = readout.rates(case["source_w"],wavelength_m)
            rows.append(dict(label=case["label"],exposure_s=float(t),relative_rms_error=float(e),
                             mean_signal_electrons_per_output=ns*t,
                             mean_reference_electrons_per_output=nl*t))
        axes[0].loglog(exposures,errors,label=case["label"],
                       linestyle="-" if case["read_electrons"] == 0 else "--")
    axes[0].axhline(target,color="black",linestyle=":",label="INT4-RTN target")
    axes[0].axhline(base.ideal_error,color="gray",linestyle=":",label="Ideal optical floor")
    axes[0].set(xlabel="Exposure per matrix-vector operation (s)",ylabel="Expected relative RMS activation error",
                ylim=(0.04,10),title="Conditional photon/read-noise budget")
    axes[0].legend(fontsize=6)
    diameters = np.geomspace(1e-5,1,120)
    powers = [sunlight_budget(wavelength_m,1,d,atmosphere,optics,coupling)["usable_w"] for d in diameters]
    axes[1].loglog(diameters*1e3,np.array(powers)*1e9)
    axes[1].set(xlabel="Collector diameter (mm)",ylabel="Selected power (nW)",
                title="One spatial mode, one polarization; 1 nm band")
    for ax in axes:
        ax.grid(True,which="both",alpha=0.2)
    fig.suptitle("Filtered sunlight feasibility estimate - not hardware validation",fontsize=11)
    fig.tight_layout()
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    fig.savefig(output/"exposure_budget.png",dpi=170)
    plt.close(fig)
    with (output/"exposure_curve.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(schema=1,model="conditional balanced-homodyne budget; matched paths",
                   run_dir=str(run_dir),wavelength_m=wavelength_m,calibration=values,
                   readout_defaults=asdict(base),optimized_signal_fraction=base.split,
                   target_int4_rtn=target,gptq4_act=metrics["gptq4_act"],
                   assumptions=dict(atmosphere=atmosphere,optics=optics,coupling=coupling,
                                    collector_diameter_m=collector_diameter_m,laser_w=laser_w),
                   cases=cases,geometry=geometry,coherence=mismatch,sha256=provenance)
    (output/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    lines = [
        "# Filtered sunlight: first-pass feasibility budget", "",
        "This is a conditional radiometry/readout estimate, not a sunlight wave-optics result or a fabrication gate.",
        "The saved ideal monochromatic matrix is held fixed; larger geometries have NOT been recompiled or validated.", "",
        "## Existing project evidence", "",
        f"- Source run: `{run_dir}`; {metrics['m']} x {metrics['n']}, {metrics['K']} plates.",
        f"- Recomputed activation error: {base.ideal_error:.6f}; INT4-RTN: {target:.6f}; GPTQ4: {metrics['gptq4_act']:.6f}.",
        f"- Useful complex-mode efficiency eta: {base.eta:.8g}; real-quadrature efficiency: {base.eta_signal:.8g}.",
        "- These are saved simulation results, not physical measurements. Ideal error already exceeds GPTQ4: more exposure cannot beat that baseline.",
        "", "## Explicit assumptions", "",
        f"- Sun is a uniform {SUN_T:g} K blackbody disk. No measured spectrum or local weather is used.",
        f"- Atmospheric transmission {atmosphere:g}, filter/collector transmission {optics:g}, spatial-mode coupling {coupling:g}: illustrative factors, not measured specifications.",
        "- 940 nm is not an optimized solar operating wavelength; real atmospheric absorption must be integrated using a measured/direct-normal spectrum.",
        f"- Collector diameter {collector_diameter_m*1000:g} mm; one spatial mode and one polarization. Power uses min(A*Omega, lambda^2).",
        "- Filter is a narrow top-hat. Coherence calculation approximates it as rectangular in frequency.",
        f"- Detector QE {base.qe:g}; signal-arm/modulator transmission {base.signal_transmission:g}; reference-arm transmission {base.reference_transmission:g}.",
        f"- Shot-optimal signal fraction {base.split:.6f}; remaining source light feeds the reference shared by all outputs.",
        f"- Compare ideal zero-read-noise detection and {read_electrons:g} electrons RMS per port per exposure. This unit differs from NoiseConfig.read_noise.",
        "- Laser power is measured at the same plane before signal/reference splitting; no laser electrical efficiency is assumed.",
        "- Perfect spatial matching, path matching, balanced detection, stable inputs, and calibrated detector gain.",
        "- Thermal intensity noise g/(Delta_nu*t) included without source-monitor normalization; all plotted times exceed many coherence times.",
        "- ADC, saturation, dark current, background light, tracking jitter, electronics bandwidth and fabrication errors omitted.",
        "", "## Exposure to match the saved INT4-RTN activation error", "",
        "| Source | Power before arm split | Read noise per port | Exposure |",
        "|---|---:|---:|---:|",
    ]
    for case in cases:
        t = case["target_time_s"]
        lines.append(f"| {case['label']} | {case['source_w']:.4g} W | {case['read_electrons']:g} e- | {t:.6g} s |")
    lines += ["", "These are exposure-only matrix-vector times, not model-token latency or achieved throughput.",
              "Longer exposures cannot repair wavelength/angle-dependent matrix distortion or the existing fabrication-noise failure.",
              "", "![Exposure and collector curves](exposure_budget.png)", "",
              "## Enlarging the same nominal free-space layout", "",
              "Using d_unit=P*pitch^2/lambda and five unit gaps (the saved run has d_rel=1):", "",
              "| Pixel pitch | Active plate width | Each unit gap | Total free-space path |",
              "|---|---:|---:|---:|"]
    for row in geometry:
        lines.append(f"| {row['pitch_um']:g} um | {row['plate_width_mm']:.3f} mm | {row['unit_gap_m']:.4g} m | {row['total_free_path_m']:.4g} m |")
    lines += ["", "These are geometry calculations only. Compact gaps require reoptimization, different optics, or smaller tiles.",
              "", "## Path matching (single scalar path difference only)", "",
              "| Bandwidth | OPD for 99% visibility | Visibility at 1 mm OPD |",
              "|---|---:|---:|"]
    for row in mismatch:
        lines.append(f"| {row['bandwidth_nm']:g} nm | {row['opd_99_mm']:.5g} mm | {row['visibility_at_1mm']:.5g} |")
    lines += ["", "Physical machine length is not the OPD. A reference can match the nominal common path; path differences between diffracted contributions still matter.",
              "The simulator drops the propagation carrier at a single wavelength; a future spectral calculation must restore relative signal/reference path phases.",
              "", "## Reproduce", "",
              "`scripts/wsl python -m owc.illumination`", "",
              "CSV contains every plotted point; JSON contains settings, computed values and SHA256 fingerprints of the input files.",
              "Run with --help to change transmission factors, collector diameter, laser power or assumed read noise.",
              "", "## What to simulate next", "",
              "1. Trace correlated signal/reference fields over wavelength, retaining relative carrier phase; sum detection statistics across incoherent spectral samples.",
              "2. Integrate illumination angles as mutually incoherent modes with their corresponding reference fields. Do not coherently add sunlight from unrelated angles.",
              "3. Recompile enlarged small tiles; include actual relief dispersion and measured manufacturing tolerances.",
              "4. Replace blackbody/flat atmosphere factors with a resolved direct-normal solar spectrum and measured filter curves.",
              "5. Bench-test transmitted power and interference visibility before committing to a large collector.",
              "", "## Sources", ""]
    lines += [f"- [{name}]({url})" for name,url in SOURCES]
    lines += ["", "Equations are derived in owc/illumination.py. No solar data or component specifications were downloaded for this calculation.", ""]
    (output/"README.md").write_text("\n".join(lines),encoding="utf-8")
    print(json.dumps(dict(calibration=values,split=base.split,cases=cases,geometry=geometry,coherence=mismatch),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run",default="runs/capacity_smollm_q/24e9d8efd1")
    parser.add_argument("--output",default="reports/sunlight_feasibility")
    parser.add_argument("--atmosphere",type=float,default=0.5)
    parser.add_argument("--optics",type=float,default=0.5)
    parser.add_argument("--coupling",type=float,default=0.5)
    parser.add_argument("--collector-diameter-m",type=float,default=0.1)
    parser.add_argument("--laser-w",type=float,default=1e-3)
    parser.add_argument("--read-electrons",type=float,default=3.0)
    args=parser.parse_args()
    generate(args.run,args.output,atmosphere=args.atmosphere,optics=args.optics,coupling=args.coupling,
             collector_diameter_m=args.collector_diameter_m,laser_w=args.laser_w,read_electrons=args.read_electrons)


if __name__ == "__main__":
    main()
