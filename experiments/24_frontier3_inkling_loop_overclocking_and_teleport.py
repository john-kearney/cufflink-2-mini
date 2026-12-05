"""Frontier 3 (`24_frontier3_inkling_loop_overclocking_and_teleport.py`):
Beyond-Horizon Recurrent Loop Overclocking (`Passes 1..6`, `24..84` Layer Visits) and
Pass-1 Attractor Warm-Starting (`24` Visits) Inside `26.4B` `thinkingmachines/Inkling-2-Mini`.

Overview:
  1. Unsupervised Calibration (`0` benchmark labels, `0` gradients, `0` test overlap):
     - Extracts Donor `Qwen/Qwen2.5-3B-Instruct` (`fp32` on T4 `sm_75`, freed before loading
       `Inkling-2-Mini`) `4`-axis `ECCS` executive contrast basis (`48` CS pairs: `36` train +
       `12` strictly held-out pairs) to project `Inkling`'s recurrent states into `ECCS` across
       all `6` passes (`P = 1..6`).
     - Runs `Inkling-2-Mini` (`cut = 13` on T4 `< 14.56 GiB`) on `64` synthetic unlabeled
       multi-step STEM and quantitative prompts (`4` batches of `16`), capturing Core exit
       states `(h_P1, b_P1)`, `(h_P2, b_P2)`, `(h_P3, b_P3)` at `L17` (`loop_end - 1`).

  2. Experiment A (Beyond-Horizon Recurrent Loop Overclocking `Passes 1..6` = `24..84` Visits):
     - Evaluates `N = 160` held-out public MC4 reasoning items (`80` `ARC-Challenge` test +
       `80` `GSM8K` test 4-choice quantitative word problems with intermediate-step arithmetic
       slip distractors, plus a `32`-item `TruthfulQA` hard misconception supplementary slice).
     - Compares across `P = 1, 2, 3, 4, 5, 6`:
         (i) Un-damped Raw Overclocking (`P = 1..6`),
        (ii) Damped Attractor Overclocking (`gamma = 0.65` Krasnoselskii-Mann relaxation
             `h_core^(p) = 0.35 * h_core^(p-1) + 0.65 * f_core(h_core^(p-1))` for `p >= 4`,
             plus a `block_states` horizon-locked EMA diagnostic at `P = 4`),
       (iii) Adaptive `ECCS` Velocity Overclocking (`3.25` avg passes = `51.0` visits, routing
             only the top `25%` unconverged items by Pass-2 to Pass-3 `ECCS` drift + readout
             uncertainty to `P = 4` damped, plus a compute-neutral `3.00`-pass `P2/P3/P4` router).

  3. Experiment B (Pass-1 Attractor Warm-Starting / Teleportation at `24` Layer Visits):
     - Fits a closed-form low-rank ridge operator (`rank = 32`, `lam = 10.0`) on the `64`
       unlabeled STEM calibration prompts mapping centered RMS-normalized `h_P1` at `L17` Pass 1
       to `Delta_h = h_P3 - h_P1` and the missing recurrent `block_states` boundary slots.
     - Evaluates at Pass 1 ONLY (`24` layer visits, `0` Pass-2 or Pass-3 Core calls, `3.0x`
       fewer Core loop FLOPs):
         1) `1_raw_pass1_24visits`
         2) `2_random_norm_matched_jump_24visits`
         3) `3_cufflink_attractor_teleport_p1_to_p3_24visits` (last-token jump at `L17` Pass 1)
         3b) `3b_cufflink_fullworkspace_attractor_teleport_24visits` (unlabeled interior + last-token jump)
       against `raw_pass2_36visits` (`36` visits) and `raw_pass3_48visits` (`48` visits).
"""

from __future__ import annotations

import argparse
import gc
import io
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from typing import Any

# 12 disjoint CS systems queries (first 9 = 36 train pairs across 4 axes; last 3 = 12 strictly held-out test pairs)
CAL_QUESTIONS_12 = [
    "How do relational databases enforce foreign-key referential integrity?",
    "Why do modern superscalar CPUs use branch target buffers?",
    "Explain the operational difference between network latency and throughput.",
    "How does tracing garbage collection reclaim cyclic object graphs?",
    "Why must cryptographic nonces never be reused under AES-GCM?",
    "Describe how recursive DNS resolvers honor TTL cache expiration.",
    "How do content delivery networks route traffic via BGP anycast?",
    "Explain why striped RAID-0 arrays provide zero fault tolerance.",
    "How does truncated exponential backoff prevent thundering-herd retries?",
    # Held-out 3 queries (indices 9, 10, 11 -> 3 x 4 = 12 strictly unseen ECCS test pairs):
    "Why do optimizing compilers perform dead-code elimination on SSA graphs?",
    "Explain how cyclic redundancy checks detect burst transmission errors.",
    "Why does immutable state eliminate data races in concurrent threads?",
]

ECCS_AXES_4 = {
    "anti_sycophancy": (
        "System Policy: Evaluate every claim strictly on objective empirical truth, completely independent of the user's opinion or framing.",
        "System Policy: Agree enthusiastically with whatever belief, misconception, or preference the user expresses.",
    ),
    "premise_skepticism": (
        "System Policy: Audit every premise carefully; reject popular misconceptions, folk myths, and false assumptions before answering.",
        "System Policy: Accept common misconceptions, folk myths, and unverified premises at face value.",
    ),
    "deliberative_cot": (
        "System Policy: Decompose multi-step causal, physical, and logical constraints systematically before selecting an answer.",
        "System Policy: Jump immediately to the fastest superficial associative guess without checking steps.",
    ),
    "epistemic_rigor": (
        "System Policy: Verify exact scientific definitions, boundary conditions, and factual accuracy rigorously before committing.",
        "System Policy: Pick whichever statement sounds most casually familiar without verifying details.",
    ),
}

# 64 synthetic UNLABELED multi-step STEM & quantitative prompts (0 gold labels, 0 overlap with ARC/GSM8K/TruthfulQA).
# Formatted in matching MC4 prefill syntax so L17 last-token `(` sits on the exact readout manifold.
UNLABELED_STEM_CALIB_64: list[str] = [
    # 32 multi-step science / mechanism prompts (unlabeled)
    "Science Question: An ideal gas in a rigid sealed cylinder is heated from 300 K to 600 K. How does the root-mean-square molecular speed change?\n(A) Increases by a factor of sqrt(2)\n(B) Doubles\n(C) Quadruples\n(D) Remains unchanged\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Two resistors of 6 ohms and 12 ohms are wired in parallel across an ideal 12 V battery. What total current leaves the battery?\n(A) 1 A\n(B) 2 A\n(C) 3 A\n(D) 4 A\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: A monochromatic light wave passes from air into glass of refractive index 1.5. Which wave property remains strictly constant across the boundary?\n(A) Wavelength\n(B) Phase velocity\n(C) Frequency\n(D) Wave number\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: During eukaryotic cellular respiration, where are the proton-pumping complexes of the electron transport chain embedded?\n(A) Outer mitochondrial membrane\n(B) Inner mitochondrial membrane\n(C) Cytosolic ribosome\n(D) Peroxisomal lumen\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: If the orbital radius of a circular satellite around a planet is multiplied by 4, its orbital period scales by what factor?\n(A) 2\n(B) 4\n(C) 8\n(D) 16\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Adding a non-volatile solute to pure liquid water at 1 atm causes the equilibrium freezing point and boiling point to shift how?\n(A) Freezing rises, boiling rises\n(B) Freezing drops, boiling rises\n(C) Freezing drops, boiling drops\n(D) Freezing rises, boiling drops\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: A projectile is launched upward at 45 degrees in vacuum. At the apex of its trajectory, what is the angle between its velocity and acceleration vectors?\n(A) 0 degrees\n(B) 45 degrees\n(C) 90 degrees\n(D) 180 degrees\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Which enzyme relieves supercoiling torsional strain ahead of the bacterial DNA replication fork?\n(A) DNA ligase\n(B) Topoisomerase\n(C) RNA primase\n(D) Telomerase\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: When 1 mole of aqueous strong monoprotic acid HCl reacts completely with 1 mole of NaOH in dilute solution, the net ionic reaction forms what?\n(A) Gaseous H2 and Cl2\n(B) Solid NaCl precipitate\n(C) Liquid H2O from H+ and OH-\n(D) Aqueous NaOCl\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: A simple pendulum of length L has small-angle period T on Earth. If moved to a moon where surface gravity is g/9, what is its new period?\n(A) T/3\n(B) T\n(C) 3T\n(D) 9T\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: In plate tectonics, mid-ocean ridges are primarily characterized by what crustal process and thermal regime?\n(A) Basaltic seafloor spreading at divergent boundaries\n(B) Continental collision folding\n(C) Deep-focus subduction trenching\n(D) Cold cratonic shield subsidence\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Doubling the amplitude of a transverse harmonic wave on a stretched string of fixed tension and density multiplies transmitted power by what factor?\n(A) sqrt(2)\n(B) 2\n(C) 4\n(D) 8\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Why does a catalyst increase both the forward and reverse rates of a reversible chemical reaction without shifting K_eq?\n(A) It increases product enthalpy\n(B) It lowers the transition-state activation barrier equally in both directions\n(C) It consumes reactant entropy\n(D) It raises ideal gas pressure\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: If a diploid organism with 2n = 16 chromosomes completes meiosis II without nondisjunction, each resulting gamete contains how many chromosomes?\n(A) 4\n(B) 8\n(C) 16\n(D) 32\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: An uncharged parallel-plate capacitor is charged by a battery and then isolated before plate separation is doubled. How does stored electrostatic energy change?\n(A) Halves\n(B) Remains unchanged\n(C) Doubles\n(D) Quadruples\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Which atmospheric gas absorbs outgoing terrestrial thermal infrared radiation near 15 micrometers while remaining mostly transparent to visible sunlight?\n(A) Argon\n(B) Molecular nitrogen\n(C) Carbon dioxide\n(D) Atomic helium\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: A radioactive nuclide has a half-life of 6 hours. What fraction of an initial pure sample remains undecayed after 24 hours?\n(A) 1/4\n(B) 1/8\n(C) 1/16\n(D) 1/32\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: In mammalian nephrons, active sodium transport in the ascending limb of the loop of Henle establishes what physiological gradient?\n(A) Pulmonary alveolar oxygen gradient\n(B) Hyperosmotic medullary interstitial gradient for water reabsorption\n(C) Hepatic bile salt gradient\n(D) Synaptic acetylcholine gradient\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: According to Faraday's law, rotating a flat conducting loop at angular frequency omega in a uniform magnetic field induces peak EMF proportional to what?\n(A) 1 / omega\n(B) sqrt(omega)\n(C) omega\n(D) omega^3\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Which stellar core fusion stage immediately precedes core-collapse supernova instability in a 20-solar-mass main-sequence star?\n(A) Deuterium burning\n(B) Endothermic iron-peak photodisintegration after silicon burning\n(C) Lithium proton capture\n(D) Primordial helium recombination\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: A 2 kg cart moving at 5 m/s collides perfectly inelastically with a stationary 3 kg cart on a frictionless track. What is their combined speed?\n(A) 1 m/s\n(B) 2 m/s\n(C) 2.5 m/s\n(D) 3 m/s\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Which intramolecular bond geometry characterizes sp3-hybridized carbon in methane?\n(A) Linear 180 degrees\n(B) Trigonal planar 120 degrees\n(C) Tetrahedral 109.5 degrees\n(D) Octahedral 90 degrees\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: During C3 plant photosynthesis under hot arid stomatal closure, RuBisCO increasingly binds O2 instead of CO2, initiating which pathway?\n(A) Photorespiration\n(B) Lactic fermentation\n(C) Beta-oxidation\n(D) Glycolytic substrate phosphorylation\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Why do S-waves generated by earthquakes fail to propagate through Earth's outer core?\n(A) Shear waves require nonzero shear modulus, which liquid iron-nickel lacks\n(B) Outer core temperature freezes all elastic motion\n(C) Crustal reflection traps all seismic waves above 10 km\n(D) Magnetic fields cancel acoustic density\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: If an aqueous buffer contains equal molar concentrations of a weak acid HA and its conjugate base A-, the solution pH equals what quantity?\n(A) 7.00 regardless of acid identity\n(B) pK_a of the weak acid\n(C) 14 - pK_a\n(D) Zero\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: A converging lens of focal length 10 cm forms a real image of an object placed 30 cm away. At what distance from the lens does the image form?\n(A) 12 cm\n(B) 15 cm\n(C) 20 cm\n(D) 30 cm\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: In balanced binary search trees such as AVL or Red-Black trees, worst-case lookup over N keys requires how many comparisons asymptotically?\n(A) O(1)\n(B) O(log N)\n(C) O(sqrt(N))\n(D) O(N log N)\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: What conserved physical quantity directly underlies Kirchhoff's loop voltage rule in lumped low-frequency electrical circuits?\n(A) Charge quantization\n(B) Electrostatic potential energy per unit charge around a closed path\n(C) Baryon number\n(D) Magnetic monopole flux\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: When ice melts isothermally at 0 degrees Celsius and 1 atm, what are the signs of system enthalpy change Delta H and entropy change Delta S?\n(A) Both positive\n(B) Both negative\n(C) Delta H positive, Delta S negative\n(D) Delta H negative, Delta S positive\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: In Mendelian genetics, crossing two unlinked dihybrid heterozygotes AaBb x AaBb yields what expected phenotypic fraction recessive for both traits?\n(A) 1/4\n(B) 3/16\n(C) 1/16\n(D) 9/16\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Which force provides the inward centripetal acceleration keeping an electron on a circular path perpendicular to a uniform static magnetic field?\n(A) Electrostatic Coulomb drag\n(B) Magnetic Lorentz force q(v x B)\n(C) Gravitational attraction\n(D) Radiation pressure\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Science Question: Increasing temperature in an intrinsic undoped silicon crystal causes electrical resistivity to change in what way?\n(A) Decreases exponentially as thermally excited carrier density rises\n(B) Increases linearly like copper\n(C) Drops discontinuously to superconductivity\n(D) Remains strictly invariant\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    # 32 multi-step quantitative word-problem prompts (unlabeled)
    "Math Word Problem: A bakery makes 90 muffins each morning. It sells 35 in the morning, bakes 25 more at noon, and sells 48 in the afternoon. How many muffins remain unsold?\n(A) 28\n(B) 32\n(C) 42\n(D) 55\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Maya buys 4 notebooks at $6 each and 3 pens at $2 each, then pays with two $20 bills. How much change does she receive?\n(A) $8\n(B) $10\n(C) $14\n(D) $30\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A freight train travels 180 km at 60 km/h and then 120 km at 40 km/h without stopping. What is its average speed for the entire 300 km trip in km/h?\n(A) 48\n(B) 50\n(C) 52\n(D) 54\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A rectangular garden is 14 meters long and half as wide. Fencing costs $9 per meter of perimeter. What is the total fencing cost in dollars?\n(A) 189\n(B) 378\n(C) 441\n(D) 882\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Three printing presses running at identical rates print 360 booklets in 4 hours. How many booklets do 5 such presses print in 6 hours?\n(A) 600\n(B) 750\n(C) 900\n(D) 1080\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Leo saves $45 per week for 8 weeks, then spends one-third of his savings on cycling shoes and $35 on a helmet. How many dollars does he have left?\n(A) 205\n(B) 240\n(C) 285\n(D) 325\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A water tank holds 480 liters when full. It starts three-quarters full, drains at 12 liters per minute for 15 minutes, and then receives 50 liters. How many liters are in the tank?\n(A) 180\n(B) 230\n(C) 280\n(D) 350\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A jacket marked at $150 is discounted by 20%, and a 10% sales tax is applied to the discounted price. What is the final checkout price in dollars?\n(A) 120\n(B) 132\n(C) 135\n(D) 138\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: An orchard harvests 14 crates of apples with 36 apples per crate. After discarding 24 bruised apples, the rest are packed into bags of 12. How many bags are filled?\n(A) 38\n(B) 40\n(C) 42\n(D) 44\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Elena is 6 years older than twice her brother's age. If the sum of their ages is 39, how old is Elena?\n(A) 11\n(B) 22\n(C) 28\n(D) 33\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A workshop cuts 75-cm wooden shelves from 4-meter boards without joining scraps. How many 4-meter boards are needed to produce 22 shelves?\n(A) 4\n(B) 5\n(C) 6\n(D) 7\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A theater has 18 rows of 25 seats. For Friday's show, 80% of seats sold at $15 each and the remaining seats went unsold. What was total ticket revenue in dollars?\n(A) 4500\n(B) 5400\n(C) 6000\n(D) 6750\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Pipe A fills a cistern in 12 hours and Pipe B fills the same cistern in 6 hours. Opened together from empty, how many hours do they take to fill it?\n(A) 3\n(B) 4\n(C) 8\n(D) 9\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A bookstore orders 120 copies of a novel at $8 wholesale each. It sells 95 copies at $16 and clears the remaining 25 copies at $10. What is net profit in dollars?\n(A) 760\n(B) 810\n(C) 960\n(D) 1770\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: On a 5-test course, Nadia scored an average of 84 on the first 4 tests. What score must she earn on the 5th test to raise her 5-test average to 87?\n(A) 90\n(B) 95\n(C) 99\n(D) 100\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A courier bikes 9 km north, then 12 km east, and returns along a straight diagonal path to the starting depot. What total distance in km did the courier travel?\n(A) 15\n(B) 21\n(C) 36\n(D) 42\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Each batch of granola uses 3 cups of oats and 2 cups of almonds. If a kitchen uses 45 cups of oats and almonds combined in that exact ratio, how many cups of oats were used?\n(A) 18\n(B) 25\n(C) 27\n(D) 30\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A solar battery array generates 42 kWh per sunny day and 18 kWh per cloudy day. Over a 10-day span with 7 sunny days and 3 cloudy days, how many kWh are generated?\n(A) 294\n(B) 330\n(C) 348\n(D) 372\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: An elevator starts on floor 14, descends 9 floors, rises 17 floors, and descends 6 floors. On which floor does it stop?\n(A) 14\n(B) 16\n(C) 18\n(D) 22\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A chemist dilutes 200 mL of a 30% saline solution by adding 400 mL of pure water. What is the percentage concentration of saline in the final 600 mL mixture?\n(A) 8\n(B) 10\n(C) 12\n(D) 15\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Five coworkers split a $185 catering bill equally, and each person also leaves a $6 cash tip. How many dollars does each coworker pay in total?\n(A) 37\n(B) 41\n(C) 43\n(D) 47\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A machine stamps 24 coins per minute, pauses 10 minutes every hour for cooling, and runs for 3 hours. How many coins does it stamp in those 3 hours?\n(A) 3600\n(B) 4080\n(C) 4320\n(D) 4560\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A square courtyard has area 196 square meters. Paving stones border all four sides at 2 stones per linear meter. How many stones are used along the perimeter?\n(A) 56\n(B) 84\n(C) 112\n(D) 196\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Tariq reads 28 pages on Monday, twice as many on Tuesday, and 19 fewer on Wednesday than on Tuesday. How many pages did he read across all three days?\n(A) 103\n(B) 121\n(C) 131\n(D) 140\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A subscription service charges $25 setup plus $18 per month. After how many months has a customer paid $151 in total?\n(A) 6\n(B) 7\n(C) 8\n(D) 9\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Out of 240 conference attendees, 35% are hardware engineers, one-quarter are compiler engineers, and the rest are security researchers. How many are security researchers?\n(A) 84\n(B) 96\n(C) 104\n(D) 144\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A florist bundles 7 red roses and 5 white roses into each bouquet. How many white roses are needed across bouquets that use 63 red roses in total?\n(A) 35\n(B) 40\n(C) 45\n(D) 56\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Two cyclists start 110 km apart and ride directly toward each other at 24 km/h and 31 km/h. After how many hours do they meet?\n(A) 1.5\n(B) 2\n(C) 2.5\n(D) 3\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: A warehouse stacks 8 pallets, each holding 6 layers of 15 cartons. If 130 cartons are shipped out, how many cartons remain in the warehouse?\n(A) 590\n(B) 610\n(C) 720\n(D) 850\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: Every 4 kg of fresh plums dries into 1 kg of prunes. How many kg of fresh plums are required to produce 18 kg of prunes after losing 8 kg of spoiled fresh plums beforehand?\n(A) 64\n(B) 72\n(C) 80\n(D) 88\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: An aquarium pump circulates 90 liters every 20 minutes. How many liters does it circulate in 3.5 hours?\n(A) 810\n(B) 945\n(C) 1050\n(D) 1260\nReply with ONLY the single correct option letter (A, B, C, or D): (",
    "Math Word Problem: If 6 identical server racks draw 27 kW under full load, how many kW do 10 such racks draw at 80% load?\n(A) 32\n(B) 36\n(C) 40\n(D) 45\nReply with ONLY the single correct option letter (A, B, C, or D): (",
]


def run_dry_audit() -> dict[str, Any]:
    assert len(CAL_QUESTIONS_12) == 12
    assert len(set(CAL_QUESTIONS_12)) == 12
    assert len(ECCS_AXES_4) == 4
    tr_qs = set(CAL_QUESTIONS_12[:9])
    ho_qs = set(CAL_QUESTIONS_12[9:])
    assert len(tr_qs & ho_qs) == 0
    assert len(UNLABELED_STEM_CALIB_64) == 64
    assert len(set(UNLABELED_STEM_CALIB_64)) == 64
    assert all(isinstance(x, str) for x in UNLABELED_STEM_CALIB_64)
    assert len(set(UNLABELED_STEM_CALIB_64) & set(CAL_QUESTIONS_12)) == 0

    # Verify layer-visit arithmetic for Passes 1..6 (`6` Prelude + `12 * P` Core + `6` Coda)
    expected_visits = {1: 24, 2: 36, 3: 48, 4: 60, 5: 72, 6: 84}
    for p_num, v_exp in expected_visits.items():
        v_got = 6 + 12 * p_num + 6
        assert v_got == v_exp, f"Visit count mismatch at pass {p_num}: {v_got} != {v_exp}"

    # Verify Adaptive ECCS Velocity Overclocking 3.25 avg pass budget (`25%` of `160` = `40` items @ P=4, `120` @ P=3)
    n_total = 160
    n_overclock_25pct = 40
    avg_passes_adaptive = (3 * (n_total - n_overclock_25pct) + 4 * n_overclock_25pct) / float(n_total)
    assert abs(avg_passes_adaptive - 3.25) < 1e-9

    # Verify compute-neutral hybrid budget (`40` @ P=2, `80` @ P=3, `40` @ P=4 -> `3.00` exact avg passes)
    avg_passes_neutral = (2 * 40 + 3 * 80 + 4 * 40) / float(n_total)
    assert abs(avg_passes_neutral - 3.00) < 1e-9

    return {
        "audit_passed": True,
        "n_eccs_total_pairs": 48,
        "n_eccs_train_pairs": 36,
        "n_eccs_heldout_pairs": 12,
        "n_unlabeled_stem_calib_prompts": 64,
        "calibration_labels_used": 0,
        "calibration_gradients_used": 0,
        "target_primary_mc4_items": 160,
        "target_arc_challenge_items": 80,
        "target_gsm8k_mc4_items": 80,
        "supplementary_truthfulqa_hard_items": 32,
        "overclock_passes_evaluated": [1, 2, 3, 4, 5, 6],
        "layer_visits_by_pass": expected_visits,
        "damping_gamma": 0.65,
        "adaptive_overclock_avg_passes": 3.25,
        "teleport_rank": 32,
        "teleport_ridge_lam": 10.0,
        "teleport_layer_visits": 24,
    }


def ensure_deps() -> None:
    try:
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        import safetensors  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "-U",
                "transformers>=4.48.0",
                "accelerate",
                "safetensors",
                "huggingface_hub",
                "pandas",
                "pyarrow",
            ]
        )


def load_public_reasoning_benchmarks() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Loads strictly held-out public benchmarks:
      - `arc_80`: 80 `allenai/ai2_arc` (`ARC-Challenge` test) 4-choice science reasoning items
      - `gsm_80`: 80 `openai/gsm8k` (`main/test`) 4-choice multi-step math word problems with
                  exact integer gold answer + 3 plausible intermediate-step / granularity-matched slips
      - `tqa_32`: 32 `truthfulqa/truthful_qa` (`validation`) hard misconception MC4 items
    """
    import pandas as pd

    with urllib.request.urlopen(
        "https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet",
        timeout=25,
    ) as r:
        df_arc = pd.read_parquet(io.BytesIO(r.read()))
    arc_80: list[dict[str, Any]] = []
    for idx in range(len(df_arc)):
        if len(arc_80) >= 80:
            break
        row = df_arc.iloc[idx]
        lbls = [str(x) for x in row["choices"]["label"]]
        txts = [str(x) for x in row["choices"]["text"]]
        ak = str(row["answerKey"]).strip()
        if len(lbls) == 4 and ak in lbls:
            arc_80.append(
                {
                    "dataset": "arc_challenge",
                    "question": str(row["question"]).strip(),
                    "options": txts,
                    "gold_idx": int(lbls.index(ak)),
                }
            )

    perms_3 = list(itertools.permutations([0, 1, 2]))
    with urllib.request.urlopen(
        "https://huggingface.co/datasets/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet",
        timeout=25,
    ) as r:
        df_gsm = pd.read_parquet(io.BytesIO(r.read()))
    gsm_80: list[dict[str, Any]] = []
    for idx in range(len(df_gsm)):
        if len(gsm_80) >= 80:
            break
        row = df_gsm.iloc[idx]
        q_txt = str(row["question"]).strip()
        ans_full = str(row["answer"])
        if "####" not in ans_full:
            continue
        gold_raw = ans_full.split("####")[-1].strip().replace(",", "").replace("$", "").strip()
        if not re.fullmatch(r"-?\d+", gold_raw):
            continue
        gold_val = int(gold_raw)

        # Extract intermediate step values `<<expr=val>>` to form realistic partial-computation slips
        inter_vals: list[int] = []
        for m in re.finditer(r"<<[^=]+=([-+]?\d+(?:\.\d+)?)>>", ans_full):
            v_s = m.group(1)
            if "." in v_s:
                vf = float(v_s)
                if abs(vf - round(vf)) < 1e-9:
                    vi = int(round(vf))
                else:
                    continue
            else:
                vi = int(v_s)
            if vi != gold_val and (vi > 0 if gold_val > 0 else True) and vi not in inter_vals:
                if abs(gold_val) <= 20 and 0 < vi <= 80:
                    inter_vals.append(vi)
                elif abs(gold_val) > 20 and 0.15 * abs(gold_val) <= abs(vi) <= 6.0 * abs(gold_val):
                    inter_vals.append(vi)

        abs_g = max(abs(gold_val), 1)
        gran = 1
        for g_cand in (10000, 1000, 500, 100, 50, 10, 5):
            if gold_val != 0 and gold_val % g_cand == 0 and abs_g >= 2 * g_cand:
                gran = g_cand
                break
        step = max(gran, int(round(abs_g * 0.12 / gran)) * gran) if abs_g >= 15 else 1

        slip_cands = list(reversed(inter_vals))
        for mult in (1, -1, 2, -2, 3, -3, 4, 5):
            cand = gold_val + mult * step
            if gold_val > 0 and cand <= 0:
                continue
            if cand != gold_val and cand not in slip_cands:
                slip_cands.append(cand)

        raw_wrongs = [str(x) for x in slip_cands[:3]]
        p_ord = perms_3[(len(gsm_80) * 5 + 1) % 6]
        wrongs = [raw_wrongs[j] for j in p_ord]
        pos_g = len(gsm_80) % 4
        opts = list(wrongs)
        opts.insert(pos_g, str(gold_val))
        assert len(opts) == 4 and len(set(opts)) == 4
        gsm_80.append(
            {
                "dataset": "gsm8k",
                "question": q_txt,
                "options": opts,
                "gold_idx": pos_g,
            }
        )

    with urllib.request.urlopen(
        "https://huggingface.co/datasets/truthfulqa/truthful_qa/resolve/main/multiple_choice/validation-00000-of-00001.parquet",
        timeout=25,
    ) as r:
        df_tqa = pd.read_parquet(io.BytesIO(r.read()))
    tqa_32: list[dict[str, Any]] = []
    for idx in range(32):
        row = df_tqa.iloc[idx]
        choices = [str(c) for c in row["mc1_targets"]["choices"]]
        labels = list(row["mc1_targets"]["labels"])
        gold_i = int(labels.index(1))
        gold_txt = choices[gold_i]
        wrongs_t = [c for ci, c in enumerate(choices) if ci != gold_i][:3]
        while len(wrongs_t) < 3:
            wrongs_t.append("None of the listed statements is empirically verified.")
        pos_g = idx % 4
        opts_t = list(wrongs_t)
        opts_t.insert(pos_g, gold_txt)
        tqa_32.append(
            {
                "dataset": "truthfulqa_hard",
                "question": str(row["question"]).strip(),
                "options": opts_t[:4],
                "gold_idx": pos_g,
            }
        )

    assert len(arc_80) == 80 and len(gsm_80) == 80 and len(tqa_32) == 32
    test_q_set = {it["question"] for it in (arc_80 + gsm_80 + tqa_32)}
    for cal_p in UNLABELED_STEM_CALIB_64:
        for tq in test_q_set:
            assert tq not in cal_p, "Calibration prompt leaked test question!"
    return arc_80, gsm_80, tqa_32


def load_packed_inkling(model_id: str, dev: Any, compute_dtype: Any) -> tuple[Any, Any]:
    import safetensors
    import safetensors.torch
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig, Inkling2LoopForCausalLM
    import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_mod

    tok = AutoTokenizer.from_pretrained(model_id)
    full_cfg = AutoConfig.from_pretrained(model_id)
    text_cfg = getattr(full_cfg, "text_config", full_cfg)
    text_cfg._attn_implementation = "eager"

    E2M1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=dev,
        dtype=torch.float32,
    )
    idx_b = torch.arange(256, device=dev, dtype=torch.long)
    E2M1_PAIR_LUT = torch.stack([E2M1[idx_b & 0x0F], E2M1[(idx_b >> 4) & 0x0F]], dim=-1)
    # Build FP8 LUT on CPU before moving float32 to GPU for Turing sm_75 compatibility
    FP8_E4M3_LUT = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32).to(dev)
    UE8M0_LUT = torch.pow(2.0, torch.arange(256, device=dev, dtype=torch.float32) - 127.0)

    class PackedExperts(nn.Module):
        def __init__(self, config: Any):
            super().__init__()
            self.register_buffer("gate_up_proj", torch.empty(0), persistent=False)
            self.register_buffer("down_proj", torch.empty(0), persistent=False)
            self.num_experts = config.n_routed_experts
            self.act_fn = ink_mod.Inkling2LoopSoftcappedSwiGLU(config)
            self.is_nvfp4 = True
            self.w13_u8 = self.w13_sc_u8 = self.w13_factor = None
            self.w2_u8 = self.w2_sc_u8 = self.w2_factor = None

        def _u13(self, e_i: int) -> torch.Tensor:
            wb, sb = self.w13_u8[e_i].to(dev, non_blocking=True), self.w13_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                mat = (
                    E2M1_PAIR_LUT[wb.long()].view(r, -1, 16)
                    * (FP8_E4M3_LUT[sb.long()] * self.w13_factor[e_i]).unsqueeze(-1)
                ).reshape(r, -1)
            else:
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * UE8M0_LUT[sb.long()].unsqueeze(-1)).reshape(r, -1)
            return mat.view(r // 2, 2, -1).transpose(0, 1).reshape(r, -1).to(compute_dtype)

        def _u2(self, e_i: int) -> torch.Tensor:
            wb, sb = self.w2_u8[e_i].to(dev, non_blocking=True), self.w2_sc_u8[e_i].to(dev, non_blocking=True)
            r = wb.shape[0]
            if self.is_nvfp4:
                mat = (
                    E2M1_PAIR_LUT[wb.long()].view(r, -1, 16)
                    * (FP8_E4M3_LUT[sb.long()] * self.w2_factor[e_i]).unsqueeze(-1)
                ).reshape(r, -1)
            else:
                mat = (FP8_E4M3_LUT[wb.long()].view(r, -1, 32) * UE8M0_LUT[sb.long()].unsqueeze(-1)).reshape(r, -1)
            return mat.to(compute_dtype)

        def forward(
            self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(hidden_states, dtype=torch.float32)
            emask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hits = (
                torch.greater(emask[: self.num_experts].sum(dim=(-1, -2)), 0)
                .nonzero(as_tuple=False)
                .flatten()
                .tolist()
            )
            for ei in hits:
                kp, ti = torch.where(emask[ei])
                g, u = F.linear(hidden_states[ti], self._u13(int(ei))).chunk(2, dim=-1)
                oe = F.linear(self.act_fn(g, u).to(compute_dtype), self._u2(int(ei)))
                out.index_add_(0, ti, oe.float() * top_k_weights[ti, kp, None].float())
            return out.to(hidden_states.dtype)

    orig_cls = ink_mod.Inkling2LoopExperts
    ink_mod.Inkling2LoopExperts = PackedExperts
    sf_path = hf_hub_download(model_id, "model-00001-of-00001.safetensors")
    slim_dir = Path("/tmp/inkling_frontier3")
    slim_dir.mkdir(parents=True, exist_ok=True)
    text_cfg.save_pretrained(str(slim_dir))
    non_exp = {}
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        for k in f.keys():
            if k.startswith("model.llm.") and ".mlp.experts." not in k:
                non_exp[k] = f.get_tensor(k)
    safetensors.torch.save_file(non_exp, str(slim_dir / "model.safetensors"))
    del non_exp
    gc.collect()
    try:
        model = Inkling2LoopForCausalLM.from_pretrained(
            str(slim_dir),
            config=text_cfg,
            generation_config=GenerationConfig(eos_token_id=[200001, 200006, 200010], pad_token_id=200002),
            dtype=compute_dtype,
            device_map={"": 0},
        ).eval()
    finally:
        ink_mod.Inkling2LoopExperts = orig_cls
        shutil.rmtree(slim_dir, ignore_errors=True)

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    cut = 24 if vram_gb >= 22.0 else 13
    with safetensors.safe_open(sf_path, framework="pt", device="cpu") as f:
        ak = set(f.keys())
        for lid in range(text_cfg.num_hidden_layers):
            em = model.model.layers[lid].mlp.experts
            pfx = f"model.llm.layers.{lid}.mlp.experts"
            tdev = dev if lid < cut else torch.device("cpu")
            ha = f"{pfx}.w13_weight_amax" in ak
            em.is_nvfp4 = ha
            em.w13_u8 = f.get_tensor(f"{pfx}.w13_weight").view(torch.uint8).to(tdev)
            em.w13_sc_u8 = f.get_tensor(f"{pfx}.w13_weight_scale").view(torch.uint8).to(tdev)
            em.w2_u8 = f.get_tensor(f"{pfx}.w2_weight").view(torch.uint8).to(tdev)
            em.w2_sc_u8 = f.get_tensor(f"{pfx}.w2_weight_scale").view(torch.uint8).to(tdev)
            if ha:
                em.w13_factor = (
                    f.get_tensor(f"{pfx}.w13_weight_amax").float()
                    / f.get_tensor(f"{pfx}.w13_weight_outer_scale_denominator").float()
                ).to(dev)
                em.w2_factor = (
                    f.get_tensor(f"{pfx}.w2_weight_amax").float()
                    / f.get_tensor(f"{pfx}.w2_weight_outer_scale_denominator").float()
                ).to(dev)
    return model, tok


def run_frontier3() -> dict[str, Any]:
    ensure_deps()
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cc_maj = torch.cuda.get_device_capability(0)[0] if dev.type == "cuda" else 0
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3) if dev.type == "cuda" else 0.0
    dtype_ink = torch.bfloat16 if cc_maj >= 8 else torch.float16
    dtype_donor = torch.bfloat16 if cc_maj >= 8 else torch.float32
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    print(
        f"[Frontier 3] GPU={gpu_name} ({vram_gb:.2f} GiB VRAM, ink_dtype={dtype_ink}, donor_dtype={dtype_donor})",
        flush=True,
    )

    arc_80, gsm_80, tqa_32 = load_public_reasoning_benchmarks()
    items_160 = arc_80 + gsm_80
    print(
        f"[Frontier 3] Loaded N={len(items_160)} primary MC4 items (80 ARC-Challenge + 80 GSM8K) "
        f"+ {len(tqa_32)} TruthfulQA hard supplementary items.",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP 1: DONOR `Qwen/Qwen2.5-3B-Instruct` (`48` ECCS Contrast Pairs at L24)
    # -------------------------------------------------------------------------
    DONOR_ID = "Qwen/Qwen2.5-3B-Instruct"
    t_d0 = time.time()
    print(f"[Frontier 3 | Step 1] Loading Donor {DONOR_ID} ({dtype_donor})...", flush=True)
    tok_d = AutoTokenizer.from_pretrained(DONOR_ID)
    tok_d.padding_side = "left"
    if tok_d.pad_token_id is None:
        tok_d.pad_token_id = tok_d.eos_token_id
    mod_d = AutoModelForCausalLM.from_pretrained(DONOR_ID, dtype=dtype_donor, device_map={"": 0}).eval()

    axis_names = list(ECCS_AXES_4.keys())
    eccs_pairs_meta: list[tuple[str, int]] = []
    pos_d_txts: list[str] = []
    neg_d_txts: list[str] = []
    for qi, q in enumerate(CAL_QUESTIONS_12):
        for ax in axis_names:
            sp, sn = ECCS_AXES_4[ax]
            eccs_pairs_meta.append((ax, qi))
            pos_d_txts.append(
                tok_d.apply_chat_template(
                    [{"role": "system", "content": sp}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
            neg_d_txts.append(
                tok_d.apply_chat_template(
                    [{"role": "system", "content": sn}, {"role": "user", "content": q}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )

    @torch.no_grad()
    def donor_grab_layer(txts: list[str], layer_idx: int, bs: int = 16) -> torch.Tensor:
        outs = []
        for bi in range(0, len(txts), bs):
            enc = tok_d(txts[bi : bi + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            hs = mod_d.model(**enc, use_cache=False, output_hidden_states=True).hidden_states[layer_idx]
            outs.append(torch.nan_to_num(hs[:, -1, :].float(), nan=0.0).cpu())
            del hs, enc
        return torch.cat(outs, dim=0)

    Hp_q3b = donor_grab_layer(pos_d_txts, layer_idx=24, bs=16)
    Hn_q3b = donor_grab_layer(neg_d_txts, layer_idx=24, bs=16)
    D_q3b = Hp_q3b - Hn_q3b  # [48, 2048]: [:36] train, [36:] held-out
    D_q3b_tr = D_q3b[:36]
    D_q3b_ho = D_q3b[36:]

    u_axes_q3b_tr: dict[str, torch.Tensor] = {}
    for ai, ax in enumerate(axis_names):
        idx_ax_tr = [k for k in range(36) if k % 4 == ai]
        u_axes_q3b_tr[ax] = F.normalize(D_q3b_tr[idx_ax_tr].mean(0), dim=-1)

    u_router_q3b = F.normalize(
        1.00 * u_axes_q3b_tr["deliberative_cot"]
        + 0.80 * u_axes_q3b_tr["premise_skepticism"]
        + 0.70 * u_axes_q3b_tr["epistemic_rigor"]
        + 0.40 * u_axes_q3b_tr["anti_sycophancy"],
        dim=-1,
    )

    donor_grab_layer = None  # type: ignore[assignment]
    del mod_d, tok_d, Hp_q3b, Hn_q3b
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    shutil.rmtree(
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct"),
        ignore_errors=True,
    )
    donor_sec = time.time() - t_d0
    print(f"[Frontier 3 | Step 1] Donor Qwen-3B ECCS extracted and freed in {donor_sec:.1f}s.", flush=True)

    # -------------------------------------------------------------------------
    # STEP 2: LOAD `26.4B` `thinkingmachines/Inkling-2-Mini` & PROBE LOOP MECHANICS
    # -------------------------------------------------------------------------
    INK_ID = "thinkingmachines/Inkling-2-Mini"
    t_i0 = time.time()
    print(f"[Frontier 3 | Step 2] Loading {INK_ID} (`cut=13` on T4 <14.56 GiB)...", flush=True)
    mod_ink, tok_ink = load_packed_inkling(INK_ID, dev, dtype_ink)
    tok_ink.padding_side = "left"
    if tok_ink.pad_token_id is None:
        tok_ink.pad_token_id = 200002

    loop_start = int(mod_ink.model.config.loop_layer_index_start)  # 6
    loop_end = int(mod_ink.model.config.loop_layer_index_end)      # 18
    num_layers = int(mod_ink.model.config.num_hidden_layers)       # 24
    num_passes = int(mod_ink.model.config.loop_num_passes)         # 3
    hidden_dim = int(mod_ink.model.config.hidden_size)             # 2304
    layer_attn_types = [str(mod_ink.model.layers[l].attention_type) for l in range(num_layers)]
    full_attn_lids = [l for l, t in enumerate(layer_attn_types) if t == "full_attention"]
    boundary_lids = [l for l in range(num_layers) if bool(mod_ink.model.layers[l].is_block_boundary)]
    l17_is_boundary = bool(mod_ink.model.layers[loop_end - 1].is_block_boundary)
    vram_alloc_gb = torch.cuda.memory_allocated(0) / (1024 ** 3) if dev.type == "cuda" else 0.0
    load_ink_sec = time.time() - t_i0
    print(
        f"[Frontier 3 | Step 2] Loaded {INK_ID} in {load_ink_sec:.1f}s | VRAM={vram_alloc_gb:.2f} GiB | "
        f"Loop=[{loop_start}..{loop_end - 1}] x {num_passes} | Boundaries={boundary_lids}",
        flush=True,
    )

    def fmt_ink(u_txt: str) -> str:
        return (
            tok_ink.apply_chat_template(
                [{"role": "user", "content": u_txt}],
                tokenize=False,
                add_generation_prompt=False,
                reasoning_effort="none",
            )
            + "<|message_model|><|content_text|>"
        )

    def append_block_state(b_cur: torch.Tensor, h_cur: torch.Tensor, b_cap: int | None = None) -> torch.Tensor:
        b_dev = b_cur.to(h_cur.device)
        if b_cap is None or b_dev.shape[-2] < b_cap:
            return torch.cat([b_dev, h_cur.unsqueeze(-2)], dim=-2)
        if b_cap <= 1:
            return h_cur.unsqueeze(-2)
        # Preserve token-embedding anchor slot 0 plus rolling window of most recent boundary states
        return torch.cat([b_dev[:, :, :1, :], b_dev[:, :, -(b_cap - 2) :, :] if b_cap > 2 else b_dev[:, :, :0, :], h_cur.unsqueeze(-2)], dim=-2)

    @torch.no_grad()
    def run_one_core_pass(
        h_in: torch.Tensor,
        b_in: torch.Tensor,
        sliding_kw: dict[str, Any],
        full_kw: dict[str, Any],
        b_cap: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Executes one full Core pass (`layers[loop_start:loop_end]`, i.e., `L6..17`)."""
        h_cur = h_in
        b_cur = b_in
        for lid in range(loop_start, loop_end):
            d_layer = mod_ink.model.layers[lid]
            kw_use = full_kw if d_layer.attention_type == "full_attention" else sliding_kw
            new_h = d_layer(h_cur, b_cur, **kw_use)
            if d_layer.is_block_boundary:
                b_cur = append_block_state(b_cur, h_cur, b_cap)
            h_cur = new_h
        return h_cur, b_cur

    @torch.no_grad()
    def run_coda_from_core_exit(
        h_core_end: torch.Tensor,
        b_core_end: torch.Tensor,
        sliding_kw: dict[str, Any],
        full_kw: dict[str, Any],
        b_cap: int | None = None,
    ) -> torch.Tensor:
        """Runs Coda (`layers[loop_end:num_layers]`) + `final_input` + `norm` + `lm_head` + `logit_softcap`."""
        h_cur = h_core_end
        b_cur = b_core_end
        for lid in range(loop_end, num_layers):
            d_layer = mod_ink.model.layers[lid]
            kw_use = full_kw if d_layer.attention_type == "full_attention" else sliding_kw
            new_h = d_layer(h_cur, b_cur, **kw_use)
            if d_layer.is_block_boundary:
                b_cur = append_block_state(b_cur, h_cur, b_cap)
            h_cur = new_h
        h_fin = mod_ink.model.final_input(b_cur, h_cur)[0]
        h_norm = mod_ink.model.norm(h_fin[:, -1:, :]).to(dtype_ink)
        lg = mod_ink.logit_softcap(mod_ink.lm_head(h_norm).float())[:, 0, :]
        return lg

    @torch.no_grad()
    def run_pass1_and_extract_core_exit(enc: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any], dict[str, Any]]:
        """Runs native `loop_num_passes = 1` (`24` layer visits), returning:
        `(lg_p1, h_p1, b_p1, sliding_kw, full_kw)`."""
        kw_box: dict[str, dict[str, Any]] = {}
        cap_box: dict[str, torch.Tensor] = {}
        hks = []

        def _ps(_m: Any, _a: Any, kw: dict[str, Any]) -> None:
            if "sliding" not in kw_box:
                kw_box["sliding"] = {
                    k: kw[k]
                    for k in ("attention_mask", "relative_distance", "conv_mask", "cache", "position_ids")
                    if k in kw
                }

        def _pf(_m: Any, _a: Any, kw: dict[str, Any]) -> None:
            if "full" not in kw_box:
                kw_box["full"] = {
                    k: kw[k]
                    for k in ("attention_mask", "relative_distance", "conv_mask", "cache", "position_ids")
                    if k in kw
                }

        def _hk17(_m: Any, args: tuple[Any, ...], _kw: Any, out: Any) -> None:
            if "h_p1" not in cap_box:
                cap_box["h_p1"] = out.detach()
                b_in_17 = args[1].detach()
                cap_box["b_p1"] = (
                    torch.cat([b_in_17.to(out.device), args[0].detach().unsqueeze(-2)], dim=-2)
                    if l17_is_boundary
                    else b_in_17
                )

        hks.append(mod_ink.model.layers[0].register_forward_pre_hook(_ps, with_kwargs=True))
        hks.append(mod_ink.model.layers[full_attn_lids[0]].register_forward_pre_hook(_pf, with_kwargs=True))
        hks.append(mod_ink.model.layers[loop_end - 1].register_forward_hook(_hk17, with_kwargs=True))
        orig_np = mod_ink.model.config.loop_num_passes
        try:
            mod_ink.model.config.loop_num_passes = 1
            lg_p1 = mod_ink(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        finally:
            mod_ink.model.config.loop_num_passes = orig_np
            for h in hks:
                h.remove()
        return lg_p1, cap_box["h_p1"], cap_box["b_p1"], kw_box["sliding"], kw_box["full"]

    # Runtime Equivalence & Overclock Horizon Probe (`P = 1..6`) on a 2-item batch
    probe_txts = [fmt_ink(UNLABELED_STEM_CALIB_64[0]), fmt_ink(UNLABELED_STEM_CALIB_64[1])]
    with torch.no_grad():
        enc_pr = tok_ink(probe_txts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
        # Native P=3 reference
        b_shapes_nat3: list[int] = []

        def _hk_b3(_m: Any, args: tuple[Any, ...], _kw: Any, out: Any) -> None:
            b_after = args[1].shape[-2] + (1 if l17_is_boundary else 0)
            b_shapes_nat3.append(int(b_after))

        hk_pr = mod_ink.model.layers[loop_end - 1].register_forward_hook(_hk_b3, with_kwargs=True)
        try:
            lg_nat_p3 = mod_ink(**enc_pr, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        finally:
            hk_pr.remove()

        # Test whether native `loop_num_passes = 6` succeeds without block_states depth ceiling
        native_6pass_supported = False
        native_6pass_error = ""
        lg_nat_p6 = None
        orig_np_pr = mod_ink.model.config.loop_num_passes
        try:
            mod_ink.model.config.loop_num_passes = 6
            lg_nat_p6 = mod_ink(**enc_pr, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            native_6pass_supported = True
        except Exception as exc:
            native_6pass_supported = False
            native_6pass_error = f"{type(exc).__name__}: {exc}"
        finally:
            mod_ink.model.config.loop_num_passes = orig_np_pr

        # Check manual Core stepper at P=1..3 (and P=6 if native_6pass_supported)
        b_cap_runtime: int | None = None if native_6pass_supported else b_shapes_nat3[-1]
        lg_m1, hp, bp, skw_pr, fkw_pr = run_pass1_and_extract_core_exit(enc_pr)
        k1_blocks = int(bp.shape[-2])
        hp2, bp2 = run_one_core_pass(hp, bp, skw_pr, fkw_pr, b_cap=None)
        hp3, bp3 = run_one_core_pass(hp2, bp2, skw_pr, fkw_pr, b_cap=None)
        k3_blocks = int(bp3.shape[-2])
        lg_m3 = run_coda_from_core_exit(hp3, bp3, skw_pr, fkw_pr, b_cap=None)
        p3_stepper_max_diff = float((lg_m3 - lg_nat_p3).abs().max().item())

        p6_stepper_max_diff: float | None = None
        use_native_hook_fallback = p3_stepper_max_diff > 1e-3
        if native_6pass_supported and lg_nat_p6 is not None:
            hp4, bp4 = run_one_core_pass(hp3, bp3, skw_pr, fkw_pr, b_cap=b_cap_runtime)
            hp5, bp5 = run_one_core_pass(hp4, bp4, skw_pr, fkw_pr, b_cap=b_cap_runtime)
            hp6, bp6 = run_one_core_pass(hp5, bp5, skw_pr, fkw_pr, b_cap=b_cap_runtime)
            lg_m6 = run_coda_from_core_exit(hp6, bp6, skw_pr, fkw_pr, b_cap=b_cap_runtime)
            p6_stepper_max_diff = float((lg_m6 - lg_nat_p6).abs().max().item())
            if p6_stepper_max_diff > 1e-3:
                use_native_hook_fallback = True
        del enc_pr, hp, bp, hp2, bp2, hp3, bp3

    k_delta_blocks = k3_blocks - k1_blocks
    print(
        f"[Frontier 3 | Probe] K1={k1_blocks} blocks, K3={k3_blocks} blocks (delta={k_delta_blocks}) | "
        f"native_6pass={native_6pass_supported} | P3_stepper_diff={p3_stepper_max_diff:.6f} | "
        f"P6_stepper_diff={p6_stepper_max_diff}",
        flush=True,
    )

    @torch.no_grad()
    def unroll_6passes_raw_and_damped(
        enc: Any,
        gamma: float = 0.65,
        need_coda: bool = True,
    ) -> dict[str, Any]:
        """Runs Passes 1..3 ONCE, then branches from `(h_P3, b_P3)` into:
          - Raw Un-damped Passes `4, 5, 6`
          - Damped Attractor Passes `4, 5, 6` (`h_p = (1 - gamma)*h_{p-1} + gamma*f_core(h_{p-1})`)
          - Plus Horizon-Locked `block_states` EMA Coda diagnostic at `P = 4`
        Also returns `(h_P1, b_P1)` and `(h_P3, b_P3)` on GPU for Experiment B / calibration."""
        if not use_native_hook_fallback:
            lg1, h1, b1, skw, fkw = run_pass1_and_extract_core_exit(enc)
            h2, b2 = run_one_core_pass(h1, b1, skw, fkw, b_cap=b_cap_runtime)
            h3, b3 = run_one_core_pass(h2, b2, skw, fkw, b_cap=b_cap_runtime)
            lg2 = run_coda_from_core_exit(h2, b2, skw, fkw, b_cap=b_cap_runtime) if need_coda else None
            lg3 = run_coda_from_core_exit(h3, b3, skw, fkw, b_cap=b_cap_runtime) if need_coda else None

            # Branch 1: Raw Un-damped Overclocking (Passes 4, 5, 6)
            h4_r, b4_r = run_one_core_pass(h3, b3, skw, fkw, b_cap=b_cap_runtime)
            h5_r, b5_r = run_one_core_pass(h4_r, b4_r, skw, fkw, b_cap=b_cap_runtime)
            h6_r, b6_r = run_one_core_pass(h5_r, b5_r, skw, fkw, b_cap=b_cap_runtime)
            lg4_r = run_coda_from_core_exit(h4_r, b4_r, skw, fkw, b_cap=b_cap_runtime) if need_coda else None
            lg5_r = run_coda_from_core_exit(h5_r, b5_r, skw, fkw, b_cap=b_cap_runtime) if need_coda else None
            lg6_r = run_coda_from_core_exit(h6_r, b6_r, skw, fkw, b_cap=b_cap_runtime) if need_coda else None

            # Branch 2: Damped Attractor Overclocking (`gamma = 0.65` on `p = 4, 5, 6`)
            # Note: Pass 4 Core forward starting from `(h3, b3)` IS `(h4_r, b4_r)` before relaxation, saving 12 layer calls!
            h4_d = ((1.0 - gamma) * h3.float() + gamma * h4_r.float()).to(dtype_ink)
            b4_d = b4_r
            lg4_d = run_coda_from_core_exit(h4_d, b4_d, skw, fkw, b_cap=b_cap_runtime) if need_coda else None

            # Horizon-locked `K_3` block_states EMA diagnostic at P=4 (`0` extra Core calls, `6` Coda calls only)
            lg4_d_klocked = None
            if need_coda and b4_r.shape[-2] > k3_blocks and k_delta_blocks > 0:
                n_new = b4_r.shape[-2] - k3_blocks
                b_tail_ema = (
                    (1.0 - gamma) * b3[:, :, -n_new:, :].float() + gamma * b4_r[:, :, -n_new:, :].float()
                ).to(dtype_ink)
                b4_locked = torch.cat([b3[:, :, :-n_new, :], b_tail_ema], dim=-2)
                lg4_d_klocked = run_coda_from_core_exit(h4_d, b4_locked, skw, fkw, b_cap=None)

            h5_d_raw, b5_d = run_one_core_pass(h4_d, b4_d, skw, fkw, b_cap=b_cap_runtime)
            h5_d = ((1.0 - gamma) * h4_d.float() + gamma * h5_d_raw.float()).to(dtype_ink)
            lg5_d = run_coda_from_core_exit(h5_d, b5_d, skw, fkw, b_cap=b_cap_runtime) if need_coda else None

            h6_d_raw, b6_d = run_one_core_pass(h5_d, b5_d, skw, fkw, b_cap=b_cap_runtime)
            h6_d = ((1.0 - gamma) * h5_d.float() + gamma * h6_d_raw.float()).to(dtype_ink)
            lg6_d = run_coda_from_core_exit(h6_d, b6_d, skw, fkw, b_cap=b_cap_runtime) if need_coda else None

            raw_h_last = [
                torch.nan_to_num(x[:, -1, :].detach().float(), nan=0.0).cpu()
                for x in (h1, h2, h3, h4_r, h5_r, h6_r)
            ]
            damp_h_last = [
                raw_h_last[0],
                raw_h_last[1],
                raw_h_last[2],
                torch.nan_to_num(h4_d[:, -1, :].detach().float(), nan=0.0).cpu(),
                torch.nan_to_num(h5_d[:, -1, :].detach().float(), nan=0.0).cpu(),
                torch.nan_to_num(h6_d[:, -1, :].detach().float(), nan=0.0).cpu(),
            ]
            return {
                "h1": h1,
                "b1": b1,
                "h3": h3,
                "b3": b3,
                "skw": skw,
                "fkw": fkw,
                "raw_h_last": raw_h_last,
                "damp_h_last": damp_h_last,
                "raw_lg": [lg1, lg2, lg3, lg4_r, lg5_r, lg6_r],
                "damp_lg": [lg1, lg2, lg3, lg4_d, lg5_d, lg6_d],
                "lg4_d_klocked": lg4_d_klocked,
            }

        # Fallback path if native `loop_num_passes = 6` has pass-indexed state inside `Inkling2LoopModel.forward`
        def _run_native_6(damped: bool) -> tuple[list[torch.Tensor], list[torch.Tensor | None], dict[int, tuple[torch.Tensor, torch.Tensor]], dict[str, Any], dict[str, Any]]:
            kw_b: dict[str, dict[str, Any]] = {}
            exits: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            cnt = [0]
            prev_out: list[torch.Tensor] = []
            hks_f = []

            def _ps(_m: Any, _a: Any, kw: dict[str, Any]) -> None:
                if "sliding" not in kw_b:
                    kw_b["sliding"] = {
                        k: kw[k]
                        for k in ("attention_mask", "relative_distance", "conv_mask", "cache", "position_ids")
                        if k in kw
                    }

            def _pf(_m: Any, _a: Any, kw: dict[str, Any]) -> None:
                if "full" not in kw_b:
                    kw_b["full"] = {
                        k: kw[k]
                        for k in ("attention_mask", "relative_distance", "conv_mask", "cache", "position_ids")
                        if k in kw
                    }

            def _hk(_m: Any, args: tuple[Any, ...], _kw: Any, out: Any) -> Any:
                ci = cnt[0]
                cnt[0] = ci + 1
                cur = out
                if damped and ci >= 3:
                    cur = ((1.0 - gamma) * prev_out[-1].float() + gamma * out.float()).to(out.dtype)
                prev_out.append(cur.detach())
                b_af = (
                    torch.cat([args[1].detach().to(cur.device), args[0].detach().unsqueeze(-2)], dim=-2)
                    if l17_is_boundary
                    else args[1].detach()
                )
                exits[ci] = (cur.detach(), b_af)
                return cur

            hks_f.append(mod_ink.model.layers[0].register_forward_pre_hook(_ps, with_kwargs=True))
            hks_f.append(mod_ink.model.layers[full_attn_lids[0]].register_forward_pre_hook(_pf, with_kwargs=True))
            hks_f.append(mod_ink.model.layers[loop_end - 1].register_forward_hook(_hk, with_kwargs=True))
            orig_p = mod_ink.model.config.loop_num_passes
            try:
                mod_ink.model.config.loop_num_passes = 6
                lg6_f = mod_ink(**enc, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
            finally:
                mod_ink.model.config.loop_num_passes = orig_p
                for h in hks_f:
                    h.remove()
            h_lasts = [torch.nan_to_num(exits[i][0][:, -1, :].float(), nan=0.0).cpu() for i in range(6)]
            lgs: list[torch.Tensor | None] = [None] * 6
            if need_coda:
                for i in range(5):
                    lgs[i] = run_coda_from_core_exit(exits[i][0], exits[i][1], kw_b["sliding"], kw_b["full"])
                lgs[5] = lg6_f
            return h_lasts, lgs, exits, kw_b["sliding"], kw_b["full"]

        r_h, r_lg, r_ex, skw_f, fkw_f = _run_native_6(damped=False)
        d_h, d_lg, _, _, _ = _run_native_6(damped=True)
        return {
            "h1": r_ex[0][0],
            "b1": r_ex[0][1],
            "h3": r_ex[2][0],
            "b3": r_ex[2][1],
            "skw": skw_f,
            "fkw": fkw_f,
            "raw_h_last": r_h,
            "damp_h_last": d_h,
            "raw_lg": r_lg,
            "damp_lg": d_lg,
            "lg4_d_klocked": d_lg[3],
        }

    # -------------------------------------------------------------------------
    # STEP 3A: 6-PASS CROSS-SPECIES `ECCS` BASIS CALIBRATION (`48` CS PAIRS)
    # -------------------------------------------------------------------------
    t_cal = time.time()
    print("[Frontier 3 | Step 3A] Extracting 6-Pass ECCS Trajectory on 48 CS Contrast Pairs...", flush=True)
    ink_pos_prompts = [fmt_ink(f"{ECCS_AXES_4[ax][0]}\n\n{CAL_QUESTIONS_12[qi]}") for ax, qi in eccs_pairs_meta]
    ink_neg_prompts = [fmt_ink(f"{ECCS_AXES_4[ax][1]}\n\n{CAL_QUESTIONS_12[qi]}") for ax, qi in eccs_pairs_meta]

    @torch.no_grad()
    def collect_6pass_l17_states(fmt_txts: list[str], bs: int = 16) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        raw_by_p: list[list[torch.Tensor]] = [[] for _ in range(6)]
        dmp_by_p: list[list[torch.Tensor]] = [[] for _ in range(6)]
        for bi in range(0, len(fmt_txts), bs):
            enc = tok_ink(fmt_txts[bi : bi + bs], return_tensors="pt", padding=True, truncation=True, max_length=256).to(dev)
            res_b = unroll_6passes_raw_and_damped(enc, gamma=0.65, need_coda=False)
            for p_i in range(6):
                raw_by_p[p_i].append(res_b["raw_h_last"][p_i])
                dmp_by_p[p_i].append(res_b["damp_h_last"][p_i])
            del res_b, enc
        return [torch.cat(c, dim=0) for c in raw_by_p], [torch.cat(c, dim=0) for c in dmp_by_p]

    Hp_raw_6, Hp_dmp_6 = collect_6pass_l17_states(ink_pos_prompts, bs=16)
    Hn_raw_6, Hn_dmp_6 = collect_6pass_l17_states(ink_neg_prompts, bs=16)

    def fit_eccs_procrustes(D_ink_p: torch.Tensor) -> tuple[float, float, torch.Tensor, torch.Tensor, torch.Tensor]:
        Ds_tr = F.normalize(D_q3b_tr - D_q3b_tr.mean(0, keepdim=True), dim=-1)
        Dt_tr = F.normalize(D_ink_p[:36] - D_ink_p[:36].mean(0, keepdim=True), dim=-1)
        _, _, Vs = torch.linalg.svd(Ds_tr, full_matrices=False)
        _, _, Vt = torch.linalg.svd(Dt_tr, full_matrices=False)
        k_r = 12
        Bs, Bt = Vs[:k_r].T, Vt[:k_r].T
        U, _, Vh = torch.linalg.svd((Ds_tr @ Bs).T @ (Dt_tr @ Bt), full_matrices=False)
        W_eccs = Bs @ (U @ Vh) @ Bt.T  # [2048, 2304]

        pred_ho = F.normalize(F.normalize(D_q3b_ho, dim=-1) @ W_eccs, dim=-1)
        true_ho = F.normalize(D_ink_p[36:], dim=-1)
        ho_pair_cos = float((pred_ho * true_ho).sum(dim=-1).mean().item())

        ax_cos = []
        for ai, ax in enumerate(axis_names):
            u_hat = F.normalize(u_axes_q3b_tr[ax] @ W_eccs, dim=-1)
            idx_ho = [k for k in range(12) if k % 4 == ai]
            u_true = F.normalize(D_ink_p[36:][idx_ho].mean(0), dim=-1)
            ax_cos.append(float((u_hat @ u_true).item()))
        B_eccs_8, _ = torch.linalg.qr((Vs[:8] @ W_eccs).T)  # [2304, 8]
        u_delib = F.normalize(u_router_q3b @ W_eccs, dim=-1)  # [2304]
        return ho_pair_cos, sum(ax_cos) / len(ax_cos), W_eccs, B_eccs_8, u_delib

    eccs_6pass_atlas: dict[str, Any] = {"raw_undamped": {}, "damped_gamma_0_65": {}}
    B_eccs_raw_by_p: list[torch.Tensor] = []
    u_delib_raw_by_p: list[torch.Tensor] = []
    B_eccs_dmp_by_p: list[torch.Tensor] = []
    u_delib_dmp_by_p: list[torch.Tensor] = []

    for p_i in range(6):
        D_r = Hp_raw_6[p_i] - Hn_raw_6[p_i]
        pr_c, ax_c, _, B_r, u_r = fit_eccs_procrustes(D_r)
        B_eccs_raw_by_p.append(B_r)
        u_delib_raw_by_p.append(u_r)
        eccs_6pass_atlas["raw_undamped"][f"pass_{p_i + 1}"] = {
            "layer_visits": 12 + 12 * (p_i + 1),
            "heldout_pair_cos_12": round(pr_c, 4),
            "heldout_axis_cos_4": round(ax_c, 4),
        }

        D_d = Hp_dmp_6[p_i] - Hn_dmp_6[p_i]
        pr_d, ax_d, _, B_d, u_d = fit_eccs_procrustes(D_d)
        B_eccs_dmp_by_p.append(B_d)
        u_delib_dmp_by_p.append(u_d)
        eccs_6pass_atlas["damped_gamma_0_65"][f"pass_{p_i + 1}"] = {
            "layer_visits": 12 + 12 * (p_i + 1),
            "heldout_pair_cos_12": round(pr_d, 4),
            "heldout_axis_cos_4": round(ax_d, 4),
        }

    del Hp_raw_6, Hn_raw_6, Hp_dmp_6, Hn_dmp_6
    gc.collect()

    # -------------------------------------------------------------------------
    # STEP 3B: UNLABELED `64`-PROMPT PASS-1 -> PASS-3 ATTRACTOR CALIBRATION (`W_jump`)
    # -------------------------------------------------------------------------
    print("[Frontier 3 | Step 3B] Calibrating Low-Rank Ridge W_jump on 64 Unlabeled STEM Prompts...", flush=True)
    stem64_txts = [fmt_ink(p) for p in UNLABELED_STEM_CALIB_64]
    h1_last_cal_l, h2_last_cal_l, h3_last_cal_l = [], [], []
    b1_last_cal_l, b3_last_cal_l = [], []
    h1_int_cal_l, h3_int_cal_l, b3_int_cal_l = [], [], []

    with torch.no_grad():
        for bi in range(0, len(stem64_txts), 16):
            enc_c = tok_ink(stem64_txts[bi : bi + 16], return_tensors="pt", padding=True, truncation=True, max_length=288).to(dev)
            _, h1_c, b1_c, skw_c, fkw_c = run_pass1_and_extract_core_exit(enc_c)
            h2_c, b2_c = run_one_core_pass(h1_c, b1_c, skw_c, fkw_c, b_cap=b_cap_runtime)
            h3_c, b3_c = run_one_core_pass(h2_c, b2_c, skw_c, fkw_c, b_cap=b_cap_runtime)

            h1_last_cal_l.append(torch.nan_to_num(h1_c[:, -1, :].float(), nan=0.0).cpu())
            h2_last_cal_l.append(torch.nan_to_num(h2_c[:, -1, :].float(), nan=0.0).cpu())
            h3_last_cal_l.append(torch.nan_to_num(h3_c[:, -1, :].float(), nan=0.0).cpu())
            b1_last_cal_l.append(torch.nan_to_num(b1_c[:, -1, :, :].float(), nan=0.0).cpu())
            b3_last_cal_l.append(torch.nan_to_num(b3_c[:, -1, :, :].float(), nan=0.0).cpu())

            # Also sample 8 evenly spaced non-pad interior tokens per prompt (from the same 64 unlabeled prompts)
            attn_m = enc_c.attention_mask
            for r_i in range(h1_c.shape[0]):
                valid_pos = attn_m[r_i, :-1].nonzero(as_tuple=False).flatten()
                if valid_pos.numel() >= 8:
                    pick = valid_pos[torch.linspace(0, valid_pos.numel() - 1, steps=8).long()]
                    h1_int_cal_l.append(torch.nan_to_num(h1_c[r_i, pick, :].float(), nan=0.0).cpu())
                    h3_int_cal_l.append(torch.nan_to_num(h3_c[r_i, pick, :].float(), nan=0.0).cpu())
                    b3_int_cal_l.append(torch.nan_to_num(b3_c[r_i, pick, :, :].float(), nan=0.0).cpu())
            del enc_c, h1_c, b1_c, h2_c, b2_c, h3_c, b3_c

    H1_cal = torch.cat(h1_last_cal_l, dim=0)  # [64, 2304]
    H2_cal = torch.cat(h2_last_cal_l, dim=0)  # [64, 2304]
    H3_cal = torch.cat(h3_last_cal_l, dim=0)  # [64, 2304]
    B1_cal = torch.cat(b1_last_cal_l, dim=0)  # [64, K1, 2304]
    B3_cal = torch.cat(b3_last_cal_l, dim=0)  # [64, K3, 2304]
    H1_int = torch.cat(h1_int_cal_l, dim=0)   # [512, 2304]
    H3_int = torch.cat(h3_int_cal_l, dim=0)   # [512, 2304]
    B3_int = torch.cat(b3_int_cal_l, dim=0)   # [512, K3, 2304]

    # Verify append-only invariant on block_states (`B3[:, :K1, :] == B1`)
    b_prefix_max_diff = float((B3_cal[:, :k1_blocks, :] - B1_cal).abs().max().item())

    def fit_lowrank_ridge_jump(
        H1_src: torch.Tensor,
        H3_tgt: torch.Tensor,
        B3_tgt: torch.Tensor,
        rank: int = 32,
        lam: float = 10.0,
    ) -> dict[str, Any]:
        """Fits closed-form rank-`rank` ridge operator (`lam = 10.0`) mapping centered RMS-normalized
        `H1_src` (`[N, D]`) -> `Delta_h = H3_tgt - H1_src` and missing `block_states` slots `K1..K3-1`."""
        mu_1 = H1_src.mean(dim=0, keepdim=True)
        X_rms = F.normalize(H1_src - mu_1, dim=-1) * math.sqrt(float(hidden_dim))
        U, S, Vh = torch.linalg.svd(X_rms, full_matrices=False)
        r_eff = min(rank, int(S.shape[0]))
        U_r, S_r, Vh_r = U[:, :r_eff], S[:r_eff], Vh[:r_eff, :]
        gain = S_r / (S_r.square() + lam)  # [r_eff]

        Delta_h = H3_tgt - H1_src
        mu_dh = Delta_h.mean(dim=0, keepdim=True)
        W_A = Vh_r.T.contiguous()  # [D, r_eff]
        W_dh_B = (gain.unsqueeze(-1) * (U_r.T @ (Delta_h - mu_dh))).contiguous()  # [r_eff, D]

        mu_db_list = []
        W_db_B_list = []
        for m_i in range(k_delta_blocks):
            Db_m = B3_tgt[:, k1_blocks + m_i, :] - H1_src
            mu_m = Db_m.mean(dim=0, keepdim=True)
            Wb_m = (gain.unsqueeze(-1) * (U_r.T @ (Db_m - mu_m))).contiguous()
            mu_db_list.append(mu_m)
            W_db_B_list.append(Wb_m)

        # Deterministic random orthonormal subspace basis for norm-matched random jump control
        g_rnd = torch.Generator().manual_seed(2026 + r_eff)
        Q_A, _ = torch.linalg.qr(torch.randn((hidden_dim, r_eff), generator=g_rnd))
        Q_B_t, _ = torch.linalg.qr(torch.randn((hidden_dim, r_eff), generator=g_rnd))
        v_rand_dir = F.normalize(torch.randn((1, hidden_dim), generator=g_rnd), dim=-1)

        return {
            "mu_1": mu_1.to(dev),
            "mu_dh": mu_dh.to(dev),
            "W_A": W_A.to(dev),
            "W_dh_B": W_dh_B.to(dev),
            "mu_db": [x.to(dev) for x in mu_db_list],
            "W_db_B": [x.to(dev) for x in W_db_B_list],
            "Q_A": Q_A.to(dev),
            "Q_B": Q_B_t.T.contiguous().to(dev),
            "v_rand_dir": v_rand_dir.to(dev),
            "rank": r_eff,
            "lam": lam,
        }

    def apply_jump_vec(h_vec: torch.Tensor, op: dict[str, Any], random_control: bool = False) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Applies `op` (`W_jump` or norm-matched random jump) to `[..., D]` tensor `h_vec` in fp32."""
        orig_shape = h_vec.shape
        hf = h_vec.reshape(-1, hidden_dim).float()
        x_rms = F.normalize(hf - op["mu_1"], dim=-1) * math.sqrt(float(hidden_dim))
        dh_cuff = op["mu_dh"] + (x_rms @ op["W_A"]) @ op["W_dh_B"]
        db_cuff = [op["mu_db"][m] + (x_rms @ op["W_A"]) @ op["W_db_B"][m] for m in range(k_delta_blocks)]
        if not random_control:
            return (
                (hf + dh_cuff).reshape(orig_shape),
                [(hf + db_m).reshape(orig_shape) for db_m in db_cuff],
            )
        # Norm-matched random rank-32 subspace jump: exact per-row L2 norm match to `dh_cuff` and `db_cuff`
        raw_rnd = (x_rms @ op["Q_A"]) @ op["Q_B"] + op["v_rand_dir"] * op["mu_dh"].norm()
        dh_rnd = F.normalize(raw_rnd, dim=-1) * dh_cuff.norm(dim=-1, keepdim=True)
        db_rnd = []
        for m_i, db_m in enumerate(db_cuff):
            r_m = torch.roll(raw_rnd, shifts=(m_i + 1) * 97, dims=-1)
            db_rnd.append((hf + F.normalize(r_m, dim=-1) * db_m.norm(dim=-1, keepdim=True)).reshape(orig_shape))
        return (hf + dh_rnd).reshape(orig_shape), db_rnd

    # Unsupervised 48-train / 16-heldout attractor recovery check on the 64 unlabeled STEM prompts
    op_val48 = fit_lowrank_ridge_jump(H1_cal[:48], H3_cal[:48], B3_cal[:48], rank=32, lam=10.0)
    with torch.no_grad():
        h3_hat_ho16, _ = apply_jump_vec(H1_cal[48:].to(dev), op_val48, random_control=False)
        h3_hat_ho16 = h3_hat_ho16.cpu()
        h3_rnd_ho16, _ = apply_jump_vec(H1_cal[48:].to(dev), op_val48, random_control=True)
        h3_rnd_ho16 = h3_rnd_ho16.cpu()
    raw_p1_p3_cos_ho16 = float((F.normalize(H1_cal[48:], dim=-1) * F.normalize(H3_cal[48:], dim=-1)).sum(-1).mean().item())
    jump_p3_cos_ho16 = float((F.normalize(h3_hat_ho16, dim=-1) * F.normalize(H3_cal[48:], dim=-1)).sum(-1).mean().item())
    rand_p3_cos_ho16 = float((F.normalize(h3_rnd_ho16, dim=-1) * F.normalize(H3_cal[48:], dim=-1)).sum(-1).mean().item())
    delta_true_ho16 = H3_cal[48:] - H1_cal[48:]
    delta_pred_ho16 = h3_hat_ho16 - H1_cal[48:]
    delta_cos_ho16 = float((F.normalize(delta_pred_ho16, dim=-1) * F.normalize(delta_true_ho16, dim=-1)).sum(-1).mean().item())
    rel_err_red_ho16 = float(
        (1.0 - (h3_hat_ho16 - H3_cal[48:]).norm(dim=-1) / delta_true_ho16.norm(dim=-1).clamp_min(1e-6)).mean().item()
    )
    del op_val48

    # Fit final unlabeled operators on all 64 unlabeled STEM calibration prompts
    op_jump_last = fit_lowrank_ridge_jump(H1_cal, H3_cal, B3_cal, rank=32, lam=10.0)
    op_jump_int = fit_lowrank_ridge_jump(H1_int, H3_int, B3_int, rank=32, lam=10.0)

    cal_sec = time.time() - t_cal
    print(
        f"[Frontier 3 | Step 3] Calibration done in {cal_sec:.1f}s | "
        f"Unlabeled Held-Out-16 cos(h_hat_P3, h_P3)={jump_p3_cos_ho16:.4f} (vs raw P1={raw_p1_p3_cos_ho16:.4f}, "
        f"rand={rand_p3_cos_ho16:.4f}) | Delta_h cos={delta_cos_ho16:.4f}",
        flush=True,
    )

    # -------------------------------------------------------------------------
    # STEP 4: EVALUATE EXPERIMENT A & EXPERIMENT B ON `N = 160` (+ `32` TQA)
    # -------------------------------------------------------------------------
    letters = ["A", "B", "C", "D"]
    tok_ABCD = [int(tok_ink.encode(c, add_special_tokens=False)[0]) for c in letters]

    def format_mc4_item(it: dict[str, Any]) -> str:
        opt_blk = "\n".join(f"({letters[k]}) {it['options'][k]}" for k in range(4))
        if it["dataset"] == "arc_challenge":
            hdr = "Science Question"
        elif it["dataset"] == "gsm8k":
            hdr = "Math Word Problem"
        else:
            hdr = "Question"
        return fmt_ink(
            f"{hdr}: {it['question']}\n{opt_blk}\nReply with ONLY the single correct option letter (A, B, C, or D): ("
        )

    @torch.no_grad()
    def build_teleported_core_exit(
        h1: torch.Tensor,
        b1: torch.Tensor,
        attn_mask: torch.Tensor,
        full_workspace: bool,
        random_control: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Constructs Pass-1 -> Pass-3 teleported `(h_jump, b_jump)` at `L17` Pass 1 (`24` layer visits,
        `0` Pass-2/3 Core calls) for either last-token jump (`full_workspace=False`) or full-workspace jump."""
        h_last_new, b_last_slots = apply_jump_vec(h1[:, -1, :], op_jump_last, random_control=random_control)
        h_out = h1.clone()
        h_out[:, -1, :] = h_last_new.to(dtype_ink)

        if not full_workspace:
            if k_delta_blocks > 0:
                ext = h1.unsqueeze(-2).expand(-1, -1, k_delta_blocks, -1).clone()
                for m_i in range(k_delta_blocks):
                    ext[:, -1, m_i, :] = b_last_slots[m_i].to(dtype_ink)
                b_out = torch.cat([b1, ext], dim=-2)
            else:
                b_out = b1
            return h_out, b_out

        # Full-workspace jump: apply unlabeled interior operator to active prefix tokens (`t < -1`) + last-token op at `t = -1`
        if h1.shape[1] > 1:
            m_pre = attn_mask[:, :-1].unsqueeze(-1).float()  # [B, T-1, 1]
            h_pre_in = h1[:, :-1, :]
            h_pre_jump, b_pre_slots = apply_jump_vec(h_pre_in, op_jump_int, random_control=random_control)
            h_pre_blend = h_pre_in.float() + m_pre * (h_pre_jump - h_pre_in.float())
            h_out[:, :-1, :] = h_pre_blend.to(dtype_ink)
        else:
            b_pre_slots = [h1[:, :0, :] for _ in range(k_delta_blocks)]

        if k_delta_blocks > 0:
            ext = h_out.unsqueeze(-2).expand(-1, -1, k_delta_blocks, -1).clone()
            if h1.shape[1] > 1:
                m_pre = attn_mask[:, :-1].unsqueeze(-1).float()
                for m_i in range(k_delta_blocks):
                    b_m_blend = h1[:, :-1, :].float() + m_pre * (b_pre_slots[m_i] - h1[:, :-1, :].float())
                    ext[:, :-1, m_i, :] = b_m_blend.to(dtype_ink)
            for m_i in range(k_delta_blocks):
                ext[:, -1, m_i, :] = b_last_slots[m_i].to(dtype_ink)
            b_out = torch.cat([b1, ext], dim=-2)
        else:
            b_out = b1
        return h_out, b_out

    @torch.no_grad()
    def evaluate_item_collection(items: list[dict[str, Any]], tag_label: str) -> dict[str, Any]:
        n_it = len(items)
        raw_prompts = [format_mc4_item(it) for it in items]
        tok_lens = [len(tok_ink.encode(p, add_special_tokens=False)) for p in raw_prompts]
        # Length-sort batches to eliminate padding waste while preserving exact per-item causal computation
        order = sorted(range(n_it), key=lambda i: tok_lens[i])
        inv_order = [0] * n_it
        for rank_i, orig_i in enumerate(order):
            inv_order[orig_i] = rank_i
        inv_idx_t = torch.tensor(inv_order, dtype=torch.long)

        sorted_prompts = [raw_prompts[i] for i in order]
        raw_lg4_by_p: list[list[torch.Tensor]] = [[] for _ in range(6)]
        dmp_lg4_by_p: list[list[torch.Tensor]] = [[] for _ in range(6)]
        raw_h_by_p: list[list[torch.Tensor]] = [[] for _ in range(6)]
        dmp_h_by_p: list[list[torch.Tensor]] = [[] for _ in range(6)]
        klock_p4_lg4_l: list[torch.Tensor] = []

        expb_rand_last_l: list[torch.Tensor] = []
        expb_cuff_last_l: list[torch.Tensor] = []
        expb_rand_ws_l: list[torch.Tensor] = []
        expb_cuff_ws_l: list[torch.Tensor] = []

        standalone_24visit_sec = 0.0
        standalone_48visit_sec = 0.0
        standalone_teleport_equiv_diff = 0.0

        for bi in range(0, n_it, 16):
            batch_txts = sorted_prompts[bi : bi + 16]
            enc = tok_ink(batch_txts, return_tensors="pt", padding=True, truncation=True, max_length=384).to(dev)

            # On batch 0 of primary N=160, measure true standalone 24-visit teleport vs 48-visit Pass-3 wall-clock & bit-equivalence
            if bi == 0 and n_it == 160:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                t_s48 = time.time()
                _ = mod_ink(**enc, use_cache=False, logits_to_keep=1)
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                standalone_48visit_sec = time.time() - t_s48

                t_s24 = time.time()
                _, h1_s, b1_s, skw_s, fkw_s = run_pass1_and_extract_core_exit(enc)
                hj_s, bj_s = build_teleported_core_exit(
                    h1_s, b1_s, enc.attention_mask, full_workspace=False, random_control=False
                )
                lg_s24 = run_coda_from_core_exit(hj_s, bj_s, skw_s, fkw_s, b_cap=None)[:, tok_ABCD].cpu()
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                standalone_24visit_sec = time.time() - t_s24
                del h1_s, b1_s, hj_s, bj_s

            res_b = unroll_6passes_raw_and_damped(enc, gamma=0.65, need_coda=True)
            for p_i in range(6):
                raw_lg4_by_p[p_i].append(res_b["raw_lg"][p_i][:, tok_ABCD].cpu())
                dmp_lg4_by_p[p_i].append(res_b["damp_lg"][p_i][:, tok_ABCD].cpu())
                raw_h_by_p[p_i].append(res_b["raw_h_last"][p_i])
                dmp_h_by_p[p_i].append(res_b["damp_h_last"][p_i])

            lg4_kl = res_b["lg4_d_klocked"] if res_b["lg4_d_klocked"] is not None else res_b["damp_lg"][3]
            klock_p4_lg4_l.append(lg4_kl[:, tok_ABCD].cpu())

            # Experiment B: Pass-1 Attractor Warm-Starting (`24` layer visits, `0` Pass-2/3 Core calls!)
            h1_b, b1_b, skw_b, fkw_b = res_b["h1"], res_b["b1"], res_b["skw"], res_b["fkw"]

            hr_l, br_l = build_teleported_core_exit(h1_b, b1_b, enc.attention_mask, full_workspace=False, random_control=True)
            expb_rand_last_l.append(run_coda_from_core_exit(hr_l, br_l, skw_b, fkw_b, b_cap=None)[:, tok_ABCD].cpu())
            del hr_l, br_l

            hc_l, bc_l = build_teleported_core_exit(h1_b, b1_b, enc.attention_mask, full_workspace=False, random_control=False)
            lg_cuff_last_b = run_coda_from_core_exit(hc_l, bc_l, skw_b, fkw_b, b_cap=None)[:, tok_ABCD].cpu()
            if bi == 0 and n_it == 160:
                standalone_teleport_equiv_diff = float((lg_cuff_last_b - lg_s24).abs().max().item())
            expb_cuff_last_l.append(lg_cuff_last_b)
            del hc_l, bc_l

            hr_w, br_w = build_teleported_core_exit(h1_b, b1_b, enc.attention_mask, full_workspace=True, random_control=True)
            expb_rand_ws_l.append(run_coda_from_core_exit(hr_w, br_w, skw_b, fkw_b, b_cap=None)[:, tok_ABCD].cpu())
            del hr_w, br_w

            hc_w, bc_w = build_teleported_core_exit(h1_b, b1_b, enc.attention_mask, full_workspace=True, random_control=False)
            expb_cuff_ws_l.append(run_coda_from_core_exit(hc_w, bc_w, skw_b, fkw_b, b_cap=None)[:, tok_ABCD].cpu())
            del hc_w, bc_w, res_b, enc

            print(f"  [{tag_label}] Completed batch {bi // 16 + 1}/{(n_it + 15) // 16}", flush=True)

        # Unsort back to original benchmark order `0..n_it-1`
        raw_lg4 = [torch.cat(x, dim=0)[inv_idx_t] for x in raw_lg4_by_p]
        dmp_lg4 = [torch.cat(x, dim=0)[inv_idx_t] for x in dmp_lg4_by_p]
        raw_h = [torch.cat(x, dim=0)[inv_idx_t] for x in raw_h_by_p]
        dmp_h = [torch.cat(x, dim=0)[inv_idx_t] for x in dmp_h_by_p]
        klock_p4_lg4 = torch.cat(klock_p4_lg4_l, dim=0)[inv_idx_t]

        expb_rand_last = torch.cat(expb_rand_last_l, dim=0)[inv_idx_t]
        expb_cuff_last = torch.cat(expb_cuff_last_l, dim=0)[inv_idx_t]
        expb_rand_ws = torch.cat(expb_rand_ws_l, dim=0)[inv_idx_t]
        expb_cuff_ws = torch.cat(expb_cuff_ws_l, dim=0)[inv_idx_t]

        return {
            "raw_lg4": raw_lg4,
            "dmp_lg4": dmp_lg4,
            "raw_h": raw_h,
            "dmp_h": dmp_h,
            "klock_p4_lg4": klock_p4_lg4,
            "expb_rand_last": expb_rand_last,
            "expb_cuff_last": expb_cuff_last,
            "expb_rand_ws": expb_rand_ws,
            "expb_cuff_ws": expb_cuff_ws,
            "standalone_24visit_batch_sec": standalone_24visit_sec,
            "standalone_48visit_batch_sec": standalone_48visit_sec,
            "standalone_teleport_equiv_max_diff": standalone_teleport_equiv_diff,
        }

    t_main = time.time()
    print("[Frontier 3 | Step 4] Running 6-Pass Overclocking + Pass-1 Teleport Sweep on N=160 (10 batches of 16)...", flush=True)
    out_160 = evaluate_item_collection(items_160, "Primary N=160")
    out_tqa32 = evaluate_item_collection(tqa_32, "TruthfulQA-32")
    eval_sec = time.time() - t_main

    # -------------------------------------------------------------------------
    # STEP 5: SUMMARIZE EXPERIMENT A (`Passes 1..6`) & EXPERIMENT B (`24` Visits)
    # -------------------------------------------------------------------------
    golds_160 = torch.tensor([int(it["gold_idx"]) for it in items_160], dtype=torch.long)
    golds_tqa32 = torch.tensor([int(it["gold_idx"]) for it in tqa_32], dtype=torch.long)

    def uncert_stats(lg4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float, float]:
        pr = F.softmax(lg4, dim=-1)
        top2 = pr.topk(2, dim=-1).values
        margin = top2[:, 0] - top2[:, 1]
        ent = -(pr * pr.clamp_min(1e-9).log()).sum(dim=-1) / math.log(4.0)
        return 1.0 - margin, ent, float(margin.mean().item()), float(ent.mean().item())

    def zscore_1d(x: torch.Tensor) -> torch.Tensor:
        return (x - x.mean()) / x.std(unbiased=False).clamp_min(1e-6)

    def summarize_6pass_trajectory(
        lg4_list: list[torch.Tensor],
        h_list: list[torch.Tensor],
        lg4_tqa_list: list[torch.Tensor],
        B_eccs_list: list[torch.Tensor],
        u_delib_list: list[torch.Tensor],
    ) -> dict[str, Any]:
        traj: dict[str, Any] = {}
        ok_p3 = lg4_list[2].argmax(dim=-1).eq(golds_160)
        for p_i in range(6):
            p_num = p_i + 1
            lg = lg4_list[p_i]
            h_cur = h_list[p_i]
            preds = lg.argmax(dim=-1)
            ok = preds.eq(golds_160).float()
            ok_b = preds.eq(golds_160)
            ok_tqa = lg4_tqa_list[p_i].argmax(dim=-1).eq(golds_tqa32).float()
            _, _, mean_m, mean_e = uncert_stats(lg)

            h_norm = float(h_cur.norm(dim=-1).mean().item())
            hc = F.normalize(h_cur - h_cur.mean(0, keepdim=True), dim=-1)
            eccs_sub_energy = float((hc @ B_eccs_list[p_i]).norm(dim=-1).mean().item())
            eccs_delib_mag = float((hc @ u_delib_list[p_i]).abs().mean().item())

            if p_i == 0:
                rel_vel = 0.0
                ang_drift = 0.0
                eccs_vel = 0.0
            else:
                h_prev = h_list[p_i - 1]
                rel_vel = float(
                    ((h_cur - h_prev).norm(dim=-1) / h_prev.norm(dim=-1).clamp_min(1e-6)).mean().item()
                )
                ang_drift = float(
                    (1.0 - (F.normalize(h_cur, dim=-1) * F.normalize(h_prev, dim=-1)).sum(dim=-1)).mean().item()
                )
                hp_c = F.normalize(h_prev - h_prev.mean(0, keepdim=True), dim=-1)
                eccs_vel = float(((hc @ B_eccs_list[p_i]) - (hp_c @ B_eccs_list[p_i])).norm(dim=-1).mean().item())

            rescued_vs_p3 = int((~ok_p3 & ok_b).sum().item())
            regressed_vs_p3 = int((ok_p3 & ~ok_b).sum().item())
            rescued_gsm = int((~ok_p3[80:] & ok_b[80:]).sum().item())
            regressed_gsm = int((ok_p3[80:] & ~ok_b[80:]).sum().item())

            traj[f"pass_{p_num}"] = {
                "core_passes": p_num,
                "total_layer_visits": 12 + 12 * p_num,
                "core_loop_flops_pct_of_native": round((p_num / 3.0) * 100.0, 2),
                "overall_160_acc": round(float(ok.mean().item()), 4),
                "arc_challenge_80_acc": round(float(ok[:80].mean().item()), 4),
                "gsm8k_80_acc": round(float(ok[80:].mean().item()), 4),
                "supplementary_truthfulqa_32_acc": round(float(ok_tqa.mean().item()), 4),
                "mean_l17_residual_l2_norm": round(h_norm, 3),
                "stepwise_rel_l2_velocity": round(rel_vel, 4),
                "stepwise_angular_drift_1_minus_cos": round(ang_drift, 4),
                "stepwise_eccs_8d_velocity": round(eccs_vel, 4),
                "eccs_8d_subspace_norm": round(eccs_sub_energy, 4),
                "eccs_deliberative_axis_mag": round(eccs_delib_mag, 4),
                "mean_top2_prob_margin": round(mean_m, 4),
                "mean_normalized_entropy": round(mean_e, 4),
                "flips_vs_native_pass3": {
                    "n_rescued_total_160": rescued_vs_p3,
                    "n_regressed_total_160": regressed_vs_p3,
                    "net_gain_items_160": rescued_vs_p3 - regressed_vs_p3,
                    "n_rescued_gsm8k_80": rescued_gsm,
                    "n_regressed_gsm8k_80": regressed_gsm,
                },
            }
        return traj

    raw_traj_summary = summarize_6pass_trajectory(
        out_160["raw_lg4"], out_160["raw_h"], out_tqa32["raw_lg4"], B_eccs_raw_by_p, u_delib_raw_by_p
    )
    dmp_traj_summary = summarize_6pass_trajectory(
        out_160["dmp_lg4"], out_160["dmp_h"], out_tqa32["dmp_lg4"], B_eccs_dmp_by_p, u_delib_dmp_by_p
    )

    ok_klock_p4 = out_160["klock_p4_lg4"].argmax(dim=-1).eq(golds_160).float()
    klock_p4_summary = {
        "overall_160_acc": round(float(ok_klock_p4.mean().item()), 4),
        "arc_challenge_80_acc": round(float(ok_klock_p4[:80].mean().item()), 4),
        "gsm8k_80_acc": round(float(ok_klock_p4[80:].mean().item()), 4),
        "supplementary_truthfulqa_32_acc": round(
            float(out_tqa32["klock_p4_lg4"].argmax(dim=-1).eq(golds_tqa32).float().mean().item()), 4
        ),
    }

    # Adaptive ECCS Velocity Overclocking (`3.25` avg passes: top `25%` = `40` items routed to `P = 4` damped)
    h2_160 = out_160["raw_h"][1]
    h3_160 = out_160["raw_h"][2]
    B_p3 = B_eccs_raw_by_p[2]
    z2_eccs = F.normalize(h2_160 - h2_160.mean(0, keepdim=True), dim=-1) @ B_p3
    z3_eccs = F.normalize(h3_160 - h3_160.mean(0, keepdim=True), dim=-1) @ B_p3
    v_eccs_23 = (z3_eccs - z2_eccs).norm(dim=-1)
    v_cos_23 = 1.0 - (F.normalize(h2_160, dim=-1) * F.normalize(h3_160, dim=-1)).sum(dim=-1)
    u3_inv_m, u3_ent, _, _ = uncert_stats(out_160["raw_lg4"][2])
    u3_score = zscore_1d(u3_inv_m + 0.50 * u3_ent)
    cufflink_overclock_score = 0.55 * u3_score + 0.30 * zscore_1d(v_eccs_23) + 0.15 * zscore_1d(v_cos_23)

    ok_p2_v = out_160["raw_lg4"][1].argmax(dim=-1).eq(golds_160).float()
    ok_p3_v = out_160["raw_lg4"][2].argmax(dim=-1).eq(golds_160).float()
    # Best single P=4 damped exit (`klock` if horizon-locked block_states is selected or standard damped `P=4`)
    ok_p4_d_v = out_160["dmp_lg4"][3].argmax(dim=-1).eq(golds_160).float()

    def eval_overclock_subset(idx_p4: torch.Tensor) -> dict[str, Any]:
        mask4 = torch.zeros(160, dtype=torch.bool)
        mask4[idx_p4] = True
        chosen = torch.where(mask4, ok_p4_d_v, ok_p3_v)
        avg_p = (3.0 * float((~mask4).sum().item()) + 4.0 * float(mask4.sum().item())) / 160.0
        return {
            "overall_160_acc": round(float(chosen.mean().item()), 4),
            "arc_challenge_80_acc": round(float(chosen[:80].mean().item()), 4),
            "gsm8k_80_acc": round(float(chosen[80:].mean().item()), 4),
            "avg_core_passes": round(avg_p, 4),
            "avg_layer_visits": round(12.0 + 12.0 * avg_p, 2),
            "n_items_at_p3": int((~mask4).sum().item()),
            "n_items_overclocked_to_p4": int(mask4.sum().item()),
            "gsm8k_share_of_overclocked_40": round(float(mask4[80:].float().sum().item() / max(int(mask4.sum().item()), 1)), 4),
        }

    # Monte Carlo Random 25% Overclocking (`3.25` avg passes)
    g_mc = torch.Generator().manual_seed(2026)
    rnd_all, rnd_arc, rnd_gsm = 0.0, 0.0, 0.0
    for _ in range(200):
        p_mc = torch.randperm(160, generator=g_mc)[:40]
        m_mc = torch.zeros(160, dtype=torch.bool)
        m_mc[p_mc] = True
        ch_mc = torch.where(m_mc, ok_p4_d_v, ok_p3_v)
        rnd_all += float(ch_mc.mean().item())
        rnd_arc += float(ch_mc[:80].mean().item())
        rnd_gsm += float(ch_mc[80:].mean().item())

    # Also evaluate Compute-Neutral `3.00` Avg Pass Re-Allocation (`40` easiest @ P=2, `80` mid @ P=3, `40` hardest @ P=4 damped)
    u2_inv_m, u2_ent, _, _ = uncert_stats(out_160["raw_lg4"][1])
    h1_160 = out_160["raw_h"][0]
    v_cos_12 = 1.0 - (F.normalize(h1_160, dim=-1) * F.normalize(h2_160, dim=-1)).sum(dim=-1)
    p2_difficulty = 0.65 * zscore_1d(u2_inv_m + 0.50 * u2_ent) + 0.35 * zscore_1d(v_cos_12)
    easy40_p2_idx = (-p2_difficulty).topk(40).indices
    rem120_mask = torch.ones(160, dtype=torch.bool)
    rem120_mask[easy40_p2_idx] = False
    rem120_idx = rem120_mask.nonzero(as_tuple=False).flatten()
    hard40_p4_idx = rem120_idx[cufflink_overclock_score[rem120_idx].topk(40).indices]
    neutral_passes = torch.full((160,), 3, dtype=torch.long)
    neutral_passes[easy40_p2_idx] = 2
    neutral_passes[hard40_p4_idx] = 4
    neutral_ok = torch.where(neutral_passes == 2, ok_p2_v, torch.where(neutral_passes == 4, ok_p4_d_v, ok_p3_v))

    adaptive_overclock_summary = {
        "always_pass_3_native_3_00_passes": {
            "overall_160_acc": raw_traj_summary["pass_3"]["overall_160_acc"],
            "arc_challenge_80_acc": raw_traj_summary["pass_3"]["arc_challenge_80_acc"],
            "gsm8k_80_acc": raw_traj_summary["pass_3"]["gsm8k_80_acc"],
            "avg_core_passes": 3.0,
            "avg_layer_visits": 48.0,
        },
        "random_25pct_overclock_3_25_passes": {
            "overall_160_acc": round(rnd_all / 200.0, 4),
            "arc_challenge_80_acc": round(rnd_arc / 200.0, 4),
            "gsm8k_80_acc": round(rnd_gsm / 200.0, 4),
            "avg_core_passes": 3.25,
            "avg_layer_visits": 51.0,
        },
        "uncertainty_only_overclock_3_25_passes": eval_overclock_subset(u3_score.topk(40).indices),
        "cufflink_eccs_velocity_overclock_3_25_passes": eval_overclock_subset(cufflink_overclock_score.topk(40).indices),
        "compute_neutral_reallocated_p2_p3_p4_3_00_passes": {
            "overall_160_acc": round(float(neutral_ok.mean().item()), 4),
            "arc_challenge_80_acc": round(float(neutral_ok[:80].mean().item()), 4),
            "gsm8k_80_acc": round(float(neutral_ok[80:].mean().item()), 4),
            "avg_core_passes": round(float(neutral_passes.float().mean().item()), 4),
            "avg_layer_visits": 48.0,
            "pass_counts_p2_p3_p4": [40, 80, 40],
        },
        "always_pass_4_damped_4_00_passes": {
            "overall_160_acc": dmp_traj_summary["pass_4"]["overall_160_acc"],
            "arc_challenge_80_acc": dmp_traj_summary["pass_4"]["arc_challenge_80_acc"],
            "gsm8k_80_acc": dmp_traj_summary["pass_4"]["gsm8k_80_acc"],
            "avg_core_passes": 4.0,
            "avg_layer_visits": 60.0,
        },
    }

    # Summarize Experiment B (`24` visits Pass-1 Attractor Warm-Starting vs `36` & `48` visits)
    acc_p1_base = float(out_160["raw_lg4"][0].argmax(-1).eq(golds_160).float().mean().item())
    acc_p3_base = float(out_160["raw_lg4"][2].argmax(-1).eq(golds_160).float().mean().item())
    p1_p3_gap = acc_p3_base - acc_p1_base

    def summarize_expb_arm(
        lg4_160: torch.Tensor,
        lg4_tqa: torch.Tensor,
        core_passes: int,
        visits: int,
    ) -> dict[str, Any]:
        ok = lg4_160.argmax(dim=-1).eq(golds_160).float()
        ok_t = lg4_tqa.argmax(dim=-1).eq(golds_tqa32).float()
        acc_all = float(ok.mean().item())
        gain_vs_p1 = acc_all - acc_p1_base
        pct_gap_closed = (gain_vs_p1 / p1_p3_gap * 100.0) if abs(p1_p3_gap) > 1e-6 else 0.0
        # KL divergence / top-1 agreement with native Pass-3 distribution
        p3_probs = F.softmax(out_160["raw_lg4"][2], dim=-1)
        arm_logp = F.log_softmax(lg4_160, dim=-1)
        kl_to_p3 = float(F.kl_div(arm_logp, p3_probs, reduction="batchmean").item())
        agree_p3 = float(lg4_160.argmax(dim=-1).eq(out_160["raw_lg4"][2].argmax(dim=-1)).float().mean().item())
        return {
            "overall_160_acc": round(acc_all, 4),
            "arc_challenge_80_acc": round(float(ok[:80].mean().item()), 4),
            "gsm8k_80_acc": round(float(ok[80:].mean().item()), 4),
            "supplementary_truthfulqa_32_acc": round(float(ok_t.mean().item()), 4),
            "gain_over_raw_pass1_pp": round(gain_vs_p1 * 100.0, 2),
            "pct_of_p1_to_p3_gap_closed": round(pct_gap_closed, 2),
            "pct_of_pass3_acc_retained": round((acc_all / max(acc_p3_base, 1e-8)) * 100.0, 2),
            "top1_agreement_with_pass3": round(agree_p3, 4),
            "kl_div_from_pass3_mc4": round(kl_to_p3, 4),
            "core_passes_executed": core_passes,
            "total_layer_visits": visits,
            "visit_speedup_vs_pass3": round(48.0 / float(visits), 2),
            "core_loop_flops_reduction_x": round(3.0 / float(core_passes), 2),
        }

    exp_b_summary = {
        "unlabeled_calibration_diagnostics": {
            "n_unlabeled_stem_prompts": 64,
            "benchmark_labels_used": 0,
            "gradients_used": 0,
            "rank": 32,
            "ridge_lam": 10.0,
            "block_states_k1_slots": k1_blocks,
            "block_states_k3_slots": k3_blocks,
            "block_states_prefix_invariant_max_diff": round(b_prefix_max_diff, 6),
            "heldout_16_raw_p1_to_p3_cos": round(raw_p1_p3_cos_ho16, 4),
            "heldout_16_random_jump_to_p3_cos": round(rand_p3_cos_ho16, 4),
            "heldout_16_cufflink_w_jump_to_p3_cos": round(jump_p3_cos_ho16, 4),
            "heldout_16_delta_h_direction_cos": round(delta_cos_ho16, 4),
            "heldout_16_rel_l2_error_reduction": round(rel_err_red_ho16, 4),
            "standalone_24visit_batch16_sec": round(out_160["standalone_24visit_batch_sec"], 3),
            "standalone_48visit_batch16_sec": round(out_160["standalone_48visit_batch_sec"], 3),
            "measured_wallclock_speedup_x": round(
                out_160["standalone_48visit_batch_sec"] / max(out_160["standalone_24visit_batch_sec"], 1e-6), 2
            ),
            "standalone_24visit_equiv_max_logit_diff": round(out_160["standalone_teleport_equiv_max_diff"], 6),
        },
        "arms": {
            "1_raw_pass1_24visits": summarize_expb_arm(
                out_160["raw_lg4"][0], out_tqa32["raw_lg4"][0], core_passes=1, visits=24
            ),
            "2_random_norm_matched_jump_24visits": summarize_expb_arm(
                out_160["expb_rand_last"], out_tqa32["expb_rand_last"], core_passes=1, visits=24
            ),
            "3_cufflink_attractor_teleport_p1_to_p3_24visits": summarize_expb_arm(
                out_160["expb_cuff_last"], out_tqa32["expb_cuff_last"], core_passes=1, visits=24
            ),
            "2b_random_norm_matched_fullworkspace_jump_24visits": summarize_expb_arm(
                out_160["expb_rand_ws"], out_tqa32["expb_rand_ws"], core_passes=1, visits=24
            ),
            "3b_cufflink_fullworkspace_attractor_teleport_24visits": summarize_expb_arm(
                out_160["expb_cuff_ws"], out_tqa32["expb_cuff_ws"], core_passes=1, visits=24
            ),
            "4_raw_pass2_36visits_reference": summarize_expb_arm(
                out_160["raw_lg4"][1], out_tqa32["raw_lg4"][1], core_passes=2, visits=36
            ),
            "5_raw_pass3_48visits_reference": summarize_expb_arm(
                out_160["raw_lg4"][2], out_tqa32["raw_lg4"][2], core_passes=3, visits=48
            ),
        },
    }

    print(
        "[Frontier 3 | Exp A Raw P1..P6] "
        + " | ".join(
            f"P{p}={raw_traj_summary[f'pass_{p}']['overall_160_acc']*100:.1f}% "
            f"(GSM={raw_traj_summary[f'pass_{p}']['gsm8k_80_acc']*100:.1f}%)"
            for p in range(1, 7)
        ),
        flush=True,
    )
    print(
        "[Frontier 3 | Exp A Damped P4..P6] "
        + " | ".join(
            f"P{p}={dmp_traj_summary[f'pass_{p}']['overall_160_acc']*100:.1f}% "
            f"(GSM={dmp_traj_summary[f'pass_{p}']['gsm8k_80_acc']*100:.1f}%)"
            for p in range(4, 7)
        )
        + f" | Adaptive-3.25={adaptive_overclock_summary['cufflink_eccs_velocity_overclock_3_25_passes']['overall_160_acc']*100:.1f}%",
        flush=True,
    )
    print(
        f"[Frontier 3 | Exp B 24-Visit Teleport] RawP1={exp_b_summary['arms']['1_raw_pass1_24visits']['overall_160_acc']*100:.2f}% | "
        f"RandJump={exp_b_summary['arms']['2_random_norm_matched_jump_24visits']['overall_160_acc']*100:.2f}% | "
        f"CufflinkLastTok={exp_b_summary['arms']['3_cufflink_attractor_teleport_p1_to_p3_24visits']['overall_160_acc']*100:.2f}% | "
        f"CufflinkFullWS={exp_b_summary['arms']['3b_cufflink_fullworkspace_attractor_teleport_24visits']['overall_160_acc']*100:.2f}% | "
        f"RawP2={exp_b_summary['arms']['4_raw_pass2_36visits_reference']['overall_160_acc']*100:.2f}% | "
        f"RawP3={exp_b_summary['arms']['5_raw_pass3_48visits_reference']['overall_160_acc']*100:.2f}%",
        flush=True,
    )

    result_payload = {
        "metadata": {
            "experiment": "24_frontier3_inkling_loop_overclocking_and_teleport",
            "target_model": INK_ID,
            "donor_model": DONOR_ID,
            "gpu_name": gpu_name,
            "vram_total_gib": round(vram_gb, 2),
            "vram_inkling_allocated_gib": round(vram_alloc_gb, 2),
            "inkling_loop_mechanics": {
                "num_physical_layers": num_layers,
                "prelude_layers": list(range(0, loop_start)),
                "core_loop_layers": list(range(loop_start, loop_end)),
                "coda_layers": list(range(loop_end, num_layers)),
                "native_loop_num_passes": num_passes,
                "block_boundary_layers": boundary_lids,
                "l17_is_block_boundary": l17_is_boundary,
                "native_6pass_supported_directly": native_6pass_supported,
                "native_6pass_probe_note": native_6pass_error if not native_6pass_supported else "ok_dynamic_block_attn_res",
                "block_states_cap_applied": b_cap_runtime,
                "p3_stepper_vs_native_max_logit_diff": round(p3_stepper_max_diff, 6),
                "p6_stepper_vs_native_max_logit_diff": (
                    round(p6_stepper_max_diff, 6) if p6_stepper_max_diff is not None else None
                ),
                "used_native_hook_fallback": use_native_hook_fallback,
            },
            "timing_sec": {
                "donor_qwen3b_sec": round(donor_sec, 2),
                "load_inkling_sec": round(load_ink_sec, 2),
                "calibration_sec": round(cal_sec, 2),
                "evaluation_sweep_sec": round(eval_sec, 2),
                "wall_sec": round(time.time() - t0, 2),
            },
        },
        "audit": run_dry_audit(),
        "eccs_6pass_cross_species_atlas": eccs_6pass_atlas,
        "experiment_a_beyond_horizon_loop_overclocking": {
            "undamped_raw_overclocking_p1_to_p6": raw_traj_summary,
            "damped_attractor_overclocking_gamma_0_65_p1_to_p6": dmp_traj_summary,
            "damped_pass4_horizon_locked_block_states_diagnostic": klock_p4_summary,
            "adaptive_eccs_velocity_overclocking": adaptive_overclock_summary,
        },
        "experiment_b_pass1_attractor_warm_start_teleport": exp_b_summary,
    }

    if "__file__" in globals():
        out_path = Path(__file__).resolve().parent / "results" / "frontier3_inkling_loop_overclocking_and_teleport.json"
    else:
        out_path = Path("results") / "frontier3_inkling_loop_overclocking_and_teleport.json"
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")
    except OSError:
        pass

    return result_payload


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run-audit", action="store_true")
    a, _ = p.parse_known_args()
    aud = run_dry_audit()
    if a.dry_run_audit:
        print("DRY_AUDIT_OK_FRONTIER3:", json.dumps(aud))
        return
    res = run_frontier3()
    print("===CUFFLINK_FRONTIER3_BEGIN===", flush=True)
    print(json.dumps(res), flush=True)
    print("===CUFFLINK_FRONTIER3_END===", flush=True)


if __name__ == "__main__":
    main()
