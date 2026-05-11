"""
fetch_wiki_concepts.py — build the ESA concept space from Wikipedia.

Run ONCE before using the ESA model:
    cd src && python fetch_wiki_concepts.py

Saves aeronautics-related Wikipedia article texts to:
    ../data/wiki_concepts.json

No API key needed — uses the public MediaWiki API.
"""

import json
import sys
import time
import urllib.request
import urllib.parse
from pathlib import Path

WIKI_API = "https://en.wikipedia.org/w/api.php"

# Seed articles: aeronautics / fluid dynamics / aerospace engineering
SEED_TITLES = [
    "Aerodynamics", "Fluid dynamics", "Reynolds number", "Mach number",
    "Boundary layer", "Turbulence", "Laminar flow", "Turbulent flow",
    "Aerofoil", "Lift (force)", "Drag (physics)", "Bernoulli's principle",
    "Navier–Stokes equations", "Euler equations (fluid dynamics)",
    "Compressible flow", "Incompressible flow", "Shock wave",
    "Subsonic and transonic flight", "Supersonic speed", "Hypersonic speed",
    "Wind tunnel", "Angle of attack", "Stall (aerodynamics)", "Vortex",
    "Pressure gradient", "Viscosity", "Dynamic viscosity", "Kinematic viscosity",
    "Density", "Pressure", "Momentum", "Conservation of mass",
    "Conservation of energy", "Ideal gas law",
    "Potential flow", "Irrotational flow", "Viscous flow",
    "Compressibility", "Specific heat ratio", "Speed of sound",
    "Prandtl number", "Strouhal number", "Grashof number", "Nusselt number",
    "Kármán vortex street", "Boundary layer thickness",
    "Displacement thickness", "Momentum thickness", "Skin friction",
    "Pressure drag", "Induced drag", "Wave drag", "Form drag",
    "NACA airfoil", "Aspect ratio (aeronautics)",
    "Wingspan", "Chord (aeronautics)", "Camber (aerodynamics)",
    "Ground effect (aerodynamics)", "Wake turbulence",
    "Kelvin–Helmholtz instability", "Rayleigh–Taylor instability",
    "Fuselage", "Wing", "Aileron", "Elevator", "Rudder", "Flap (aeronautics)",
    "Jet engine", "Turbofan", "Turboprop", "Turbojet", "Ramjet",
    "Rocket engine", "Propulsion", "Thrust", "Aircraft", "Helicopter",
    "Fixed-wing aircraft", "Glider (aircraft)",
    "Structural engineering", "Fatigue (material)", "Buckling",
    "Stress (mechanics)", "Strain (mechanics)", "Young's modulus",
    "Thermal expansion", "Heat transfer", "Thermal conduction",
    "Convective heat transfer", "Thermal radiation",
    "Mach wave", "Oblique shock", "Normal shock wave", "Expansion fan",
    "Gas dynamics", "Isentropic process", "Adiabatic process",
    "Stagnation point", "Stagnation pressure", "Stagnation temperature",
    "Lift coefficient", "Drag coefficient", "Pitching moment",
    "Airspeed", "True airspeed", "Indicated airspeed",
    "Flutter (aeronautics)", "Aeroelasticity",
    "Panel method (aerodynamics)", "Computational fluid dynamics",
    "Finite element method", "Finite difference method",
    "Turbulence modeling", "Large eddy simulation",
    "Reynolds-averaged Navier–Stokes equations",
    "Prandtl–Glauert singularity", "Critical Mach number",
    "Aeroacoustics", "Sonic boom",
    "Atmosphere of Earth", "Standard atmosphere", "Troposphere",
    "Stratosphere", "Air density", "International Standard Atmosphere",
    "Aeronautics", "Aerospace engineering", "Avionics",
    "Flight mechanics", "Stability derivatives", "Static margin",
    "Phugoid", "Dutch roll",
    "Torsion (mechanics)", "Bending moment", "Shear force",
    "Monocoque", "Composite material",
    "Carbon fiber reinforced polymer", "Aluminium alloy",
    "Aircraft structures", "Trailing edge", "Leading edge",
    "Flow separation", "Adverse pressure gradient",
    "Boundary layer control", "Laminar flow control",
    "Vortex generator", "Winglet", "Delta wing", "Swept wing",
    "Transonic", "Hypersonic flow", "Supersonic flow",
    "Mach cone", "Prandtl–Meyer expansion fan",
    "Circulation (fluid dynamics)", "Vorticity",
    "Stream function", "Velocity potential",
    "Continuity equation", "Equation of state",
    "First law of thermodynamics", "Entropy",
    "Specific impulse", "Combustion", "Combustion chamber",
    "Nozzle", "De Laval nozzle", "Diffuser",
    "Propeller", "Rotor (electric)", "Turbine blade",
    "Compressor", "Centrifugal compressor", "Axial compressor",
    "Intake", "Afterburner", "Bypass ratio",
    "Angle of incidence", "Dihedral (aeronautics)",
    "Sweep angle", "Taper ratio", "Aspect ratio",
    "Wing loading", "Thrust-to-weight ratio",
    "Aircraft flight mechanics", "Neutral point",
    "Short period (oscillation)", "Roll", "Pitch", "Yaw",
    "Control surface", "Stabilizer (aeronautics)",
    "Maneuvering speed", "Stall speed", "Takeoff", "Landing",
    "Glide ratio", "Lift-to-drag ratio",
    "Pressure coefficient", "Velocity profile",
    "Flat plate", "Pipe flow", "Channel flow",
    "Poiseuille flow", "Couette flow",
    "Rayleigh number", "Taylor number", "Ekman number",
    "Froude number", "Weber number", "Euler number (physics)",
    "Dimensionless quantity", "Dimensional analysis",
    "Buckingham π theorem",
    # Broad numerical / mathematical concepts
    "Finite element method", "Finite difference method", "Finite volume method",
    "Numerical methods for ordinary differential equations",
    "Linear algebra", "Matrix (mathematics)", "Eigenvalues and eigenvectors",
    "Singular value decomposition", "Principal component analysis",
    "Ordinary differential equation", "Partial differential equation",
    "Fourier transform", "Laplace transform",
    "Calculus of variations", "Perturbation theory",
    "Stability theory", "Dynamical system",
    # Heat transfer / thermodynamics
    "Heat equation", "Fourier's law of heat conduction",
    "Newton's law of cooling", "Stefan–Boltzmann law",
    "Thermal boundary layer", "Prandtl number",
    "Nusselt number", "Grashof number",
    "Enthalpy", "Entropy (thermodynamics)", "Gibbs free energy",
    "Rankine cycle", "Carnot cycle",
    # Structural mechanics
    "Beam theory", "Euler–Bernoulli beam theory", "Timoshenko beam theory",
    "Plate theory", "Shell theory",
    "Elasticity (physics)", "Plasticity (physics)",
    "Fracture mechanics", "Fatigue (material)",
    "Torsion (mechanics)", "Bending", "Shear stress",
    "Column (structural)", "Buckling", "Critical load",
    # Materials
    "Steel", "Aluminium alloy", "Titanium alloy", "Composite material",
    "Carbon fiber reinforced polymer", "Glass-reinforced plastic",
    "Creep (deformation)", "Yield (engineering)", "Ultimate tensile strength",
    # Physics
    "Newton's laws of motion", "Conservation of momentum",
    "Wave equation", "Acoustic wave", "Sound",
    "Electromagnetic wave", "Maxwell's equations",
    "Quantum mechanics", "Statistical mechanics",
    "Classical mechanics", "Rigid body", "Rotation",
    "Vibration", "Harmonic oscillator", "Resonance",
    # Chemistry / combustion
    "Chemical kinetics", "Combustion", "Flame",
    "Detonation", "Deflagration", "Stoichiometry",
    "Activation energy", "Arrhenius equation",
    # General engineering
    "Control theory", "PID controller", "Transfer function",
    "Feedback", "Signal processing", "Fourier analysis",
    "Optimization", "Linear programming", "Gradient descent",
    # Fluid mechanics (more specific)
    "Darcy–Weisbach equation", "Bernoulli's equation",
    "Hydrostatics", "Hydraulics",
    "Open-channel flow", "Pipe flow",
    "Groundwater flow", "Porous medium",
    "Non-Newtonian fluid", "Viscoelasticity",
    "Surface tension", "Capillary action", "Wetting",
    "Cavitation", "Multiphase flow", "Buoyancy",
]

# Wikipedia categories to pull additional titles from.
# Mix of aeronautics-specific AND broad scientific/engineering domains so that
# different Cranfield sub-topics (aero, heat transfer, structures, numerics …)
# activate different subsets of the concept space.
SEED_CATEGORIES = [
    # Aeronautics domain
    "Aerodynamics",
    "Fluid_dynamics",
    "Aerospace_engineering",
    "Fluid_mechanics",
    "Gas_dynamics",
    # Broad science & engineering — provides discriminative contrast
    "Applied_mathematics",
    "Numerical_analysis",
    "Differential_equations",
    "Classical_mechanics",
    "Thermodynamics",
    "Heat_transfer",
    "Solid_mechanics",
    "Materials_science",
    "Computational_science",
    "Physical_chemistry",
    "Electromagnetism",
]


def wiki_get(params, retries=3):
    params["format"] = "json"
    url = WIKI_API + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "NLP-Course-ESA/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return json.loads(r.read())
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(1.0)


def fetch_category(cat, limit=100):
    try:
        data = wiki_get({
            "action": "query",
            "list": "categorymembers",
            "cmtitle": f"Category:{cat}",
            "cmlimit": str(limit),
            "cmtype": "page",
        })
        return [m["title"] for m in data["query"]["categorymembers"]]
    except Exception as e:
        print(f"  [warn] category '{cat}': {e}")
        return []


def fetch_extracts_batch(titles):
    """Fetch article intro text for up to 20 titles at once."""
    try:
        data = wiki_get({
            "action": "query",
            "prop": "extracts",
            "exintro": "true",      # introduction paragraph only (reliable content)
            "explaintext": "true",
            "titles": "|".join(titles),
        })
        results = {}
        for page in data["query"]["pages"].values():
            title = page.get("title", "")
            text = page.get("extract", "") or ""
            text = text.strip()
            if len(text.split()) >= 30:
                results[title] = text[:5000]
        return results
    except Exception as e:
        print(f"  [warn] batch fetch failed: {e}")
        return {}


def main():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    data_dir.mkdir(exist_ok=True)
    out_path = data_dir / "wiki_concepts.json"

    # ── Collect titles from seed list and categories ──────────────────────
    all_titles = set(SEED_TITLES)
    print(f"Seed articles: {len(all_titles)}")
    for cat in SEED_CATEGORIES:
        members = fetch_category(cat)
        all_titles.update(members)
        print(f"  Category '{cat}': +{len(members)} → {len(all_titles)} total")
        time.sleep(0.8)

    all_titles = sorted(all_titles)
    print(f"\nFetching text for {len(all_titles)} articles ...")

    # ── Batch-fetch extracts (20 titles per request) ──────────────────────
    BATCH = 20
    concepts = {}
    batches = [all_titles[i : i + BATCH] for i in range(0, len(all_titles), BATCH)]
    for i, batch in enumerate(batches):
        results = fetch_extracts_batch(batch)
        concepts.update(results)
        done = min((i + 1) * BATCH, len(all_titles))
        print(f"  [{done}/{len(all_titles)}] {len(concepts)} valid articles", end="\r", flush=True)
        time.sleep(1.0)

    print(f"\n\nFetched {len(concepts)} concepts with sufficient text.")
    json.dump(concepts, open(out_path, "w"), indent=2, ensure_ascii=False)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
