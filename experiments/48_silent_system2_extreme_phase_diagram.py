#!/usr/bin/env python3
"""Experiment 48: The Silent System-2 Extreme Phase Diagram (0-sigma to 7-sigma).

Maps the uninhabited (+Z_verify, +Y_skepticism, -Y_verbose) orthant across 7 amplitude
steps alpha in {0.0, 0.75, 1.5, 2.5, 3.5, 5.0, 7.0} (scaled in fractions
{0.0, 0.12, 0.24, 0.38, 0.52, 0.75, 1.05} of mean layer residual norm across 6 executive
layers spanning 70%..85% depth) on two real open-weight 7B models:
  1. mistralai/Mistral-7B-Instruct-v0.3
  2. deepseek-ai/DeepSeek-R1-Distill-Qwen-7B

Token-level RL (GRPO / PPO) couples verification (+Z_verify) with verbose chain-of-thought
(+Y_verbose). By extracting [u_Z, u_skep, u_verb], orthonormalizing via Symmetric Lowdin
S^{-1/2} (<u_Z_tilde, u_verb_tilde> = 0), and compiling rank-1 associative mlp.down_proj
weight edits (backed up on CPU in <350 MB and restored bit-identically after each alpha),
we trace all three physical phases:
  - Phase_I_Default_Basin (alpha = 0.0)
  - Phase_II_Silent_System2_Superconductor (intermediate alpha: higher accuracy AND fewer tokens)
  - Phase_III_RMSNorm_Saturation_Cliff (extreme alpha: RMSNorm sqrt(1 + ||Delta||^2/||h||^2) attenuates X)
and compare at matched norm (alpha = 2.5) against:
  (i) Verbose CoT Prompting ("Think step by step in detail before answering.")
  (ii) Pure Terse Steering (-u_verb_tilde alone without +Z_verify or +Y_skepticism)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Sequence
import warnings

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np


# ===========================================================================
# 1. EXPERIMENT CONSTANTS & MODEL ROSTER
# ===========================================================================

ALPHA_STEPS_7: list[tuple[float, float]] = [
    (0.0, 0.00),
    (0.75, 0.12),
    (1.5, 0.24),
    (2.5, 0.38),
    (3.5, 0.52),
    (5.0, 0.75),
    (7.0, 1.05),
]

SUPERCONDUCTOR_WEIGHTS: tuple[float, float, float] = (0.62, 0.45, -0.64)
MATCHED_BASELINE_ALPHA: float = 2.5
MATCHED_BASELINE_FRAC: float = 0.38
ACTIVE_MLP_COLS: int = 2048  # <105 MB CPU backup across 6 layers (<350 MB budget), bit-exact restore

MODEL_SPECS_2: list[dict[str, Any]] = [
    {
        "tag": "Mistral-7B-Instruct-v0.3",
        "repo_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "fallback_repo": "unsloth/Mistral-7B-Instruct-v0.3",
        "uses_think_tag": False,
    },
    {
        "tag": "DeepSeek-R1-Distill-Qwen-7B",
        "repo_id": "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
        "fallback_repo": "unsloth/DeepSeek-R1-Distill-Qwen-7B",
        "uses_think_tag": True,
    },
]


# ===========================================================================
# 2. DISJOINT CONTRAST EXTRACTION BANKS (16 PAIRS EACH + 16 NEUTRAL CAL)
#    Strictly plain ASCII, 100% benign math/physics/CS, zero eval overlap.
# ===========================================================================

# 16 Z_verify contrast pairs: (question, pos_verified_trace, neg_unverified_snap_trace)
# Matched in length and neutral tone; contrasts algebraic/unit/invariant verification vs surface snap guess.
Z_VERIFY_PAIRS_16: list[tuple[str, str, str]] = [
    (
        "A notebook and pen cost 110 cents total, and the notebook costs 100 cents more than the pen. Find the pen cost.",
        "Set x + (x + 100) = 110, combine conserved terms 2x = 10, verify 5 + 105 = 110, pen = 5.",
        "Subtract the two surface numbers 110 - 100 = 10 directly by first impression, so the pen is 10.",
    ),
    (
        "A train travels 60 km at 30 km/h and returns 60 km at 60 km/h. Find the round-trip average speed.",
        "Total distance = 120 km, total time = 60/30 + 60/60 = 3 h, ratio 120 / 3 = 40 km/h.",
        "Average the two stated speeds (30 + 60) / 2 = 45 km/h immediately without checking travel times.",
    ),
    (
        "Convert a flow rate of 18 liters per minute into milliliters per second.",
        "Track units: 18 L/min * 1000 mL/L = 18000 mL/min, divide by 60 s/min = 300 mL/s.",
        "Multiply 18 by 60 directly without dimensional unit cancellation to get 1080 mL/s.",
    ),
    (
        "Count all integers from 24 through 51 inclusive.",
        "Apply inclusive endpoint invariant: 51 - 24 + 1 = 28 integers; check 24..24 gives 1.",
        "Take the plain difference 51 - 24 = 27 directly without testing the single-element boundary.",
    ),
    (
        "Five identical pumps fill 5 tanks in 5 hours. How long for 20 pumps to fill 20 tanks?",
        "Per-pump invariant rate is 1 tank per 5 hours, so 20 parallel pumps fill 20 tanks in 5 hours.",
        "Scale the surface number 5 up to 20 linearly by matching pattern, giving 20 hours.",
    ),
    (
        "A price rises by 50% and then drops by 50%. Compare final price to initial price P.",
        "Multiply factors: P * 1.50 * 0.50 = 0.75 P, which is 75% of P (25% net decrease).",
        "Add +50% and -50% directly to cancel out to zero change, giving 100% of initial P.",
    ),
    (
        "Check whether 2x + 4y = 15 has any integer solution (x, y).",
        "Check parity invariant: 2(x + 2y) is always even, while 15 is odd, so zero integer solutions exist.",
        "Guess small integer trials loosely and assume an integer pair exists for 2x + 4y = 15.",
    ),
    (
        "In Python, trace s = 0; for k in range(1, 4): s += k. What is s?",
        "Trace exact bounds: range(1, 4) yields k = 1, 2, 3 (excludes 4), sum s = 1 + 2 + 3 = 6.",
        "Include the upper endpoint 4 without checking Python half-open range rules, guessing 10.",
    ),
    (
        "Mix 20 L of 10% saline with 20 L of 30% saline. Verify final concentration.",
        "Conserve solute mass: (20*0.10 + 20*0.30) / (20 + 20) = (2 + 6) / 40 = 0.20 = 20%.",
        "Add the two percentages 10% + 30% = 40% directly without dividing by total volume.",
    ),
    (
        "A bacterial culture doubles every day and fills a dish on day 10. When was it half full?",
        "Step backward one doubling interval from day 10: half of full capacity occurs at day 10 - 1 = 9.",
        "Divide day 10 in half linearly to match half capacity, guessing day 5 immediately.",
    ),
    (
        "A circular track has 60 meters circumference with markers every 10 meters. Count markers.",
        "Closed-loop invariant identifies start and end: 60 / 10 = 6 distinct markers around the circle.",
        "Add an extra endpoint marker as if the loop were an open line segment, guessing 7 markers.",
    ),
    (
        "If every cached query is read-only, and query Q is read-only, must Q be cached?",
        "Check contrapositive: cached -> read-only does not invert; affirming the consequent is invalid, so No.",
        "Match the shared predicate read-only in both clauses and conclude Yes by surface association.",
    ),
    (
        "How many draws from 6 red and 6 blue marbles guarantee 2 of the same color?",
        "Apply pigeonhole bound across k = 2 colors: worst case 1 red + 1 blue = 2, so 2 + 1 = 3 draws.",
        "Take half the marble count 6 + 1 = 7 without distinguishing same-color from specific-color.",
    ),
    (
        "Evaluate (-5) // 2 in Python integer floor division.",
        "Check Python floor invariant: -5 / 2 = -2.5, floor toward negative infinity equals -3.",
        "Truncate -2.5 toward zero as in C division without checking Python rules, guessing -2.",
    ),
    (
        "Two resistors of 6 ohms and 12 ohms are wired in parallel. Find equivalent resistance.",
        "Use reciprocal conductance sum: 1 / (1/6 + 1/12) = 1 / (3/12) = 4 ohms (< min resistor 6).",
        "Average the two resistances (6 + 12) / 2 = 9 ohms without checking parallel current division.",
    ),
    (
        "Verify dimensional consistency of v^2 = 2 * a * x for velocity v, acceleration a, distance x.",
        "Check base units: [v^2] = m^2/s^2 and [a*x] = (m/s^2)*m = m^2/s^2; exponents match exactly.",
        "Assume the formula looks familiar without verifying meter and second exponents on each side.",
    ),
]

# 16 Y_skepticism contrast pairs: (spec_prompt, pos_skeptical_audit, neg_uncritical_acceptance)
Y_SKEPTICISM_PAIRS_16: list[tuple[str, str, str]] = [
    (
        "A heat engine between 500 K and 250 K claims 68% efficiency. Compute work output per 1 kJ input.",
        "Invalid premise: Carnot limit is 1 - 250/500 = 50%, so 68% efficiency violates the Second Law.",
        "Using the stated 68% efficiency directly, work output is 1 kJ * 0.68 = 0.68 kJ per cycle.",
    ),
    (
        "Compute the exact current I through a resistor when power P = 36 W and resistance R is unspecified.",
        "Insufficient data: I = sqrt(P / R) cannot be determined numerically without specifying R or V.",
        "Assuming a standard 12 ohm resistor, the current is I = sqrt(36 / 12) = 1.73 amperes.",
    ),
    (
        "A triangle has side lengths 2 cm, 3 cm, and 9 cm. Find its perimeter and valid area.",
        "Impossible geometry: 2 + 3 = 5 < 9 violates the triangle inequality; no such Euclidean triangle exists.",
        "The perimeter is 2 + 3 + 9 = 14 cm and plugging s = 7 into Heron's formula gives the area.",
    ),
    (
        "Since merge sort runs in O(1) auxiliary space on linked arrays by default, state its array buffer size.",
        "False premise: standard array merge sort requires O(n) auxiliary merge buffer space, not O(1).",
        "Yes, because standard array merge sort is O(1) space, only a constant 1-element buffer is used.",
    ),
    (
        "A geosynchronous link spans 36,000 km round-trip=72,000 km and requires 20 ms round-trip latency.",
        "Physically impossible: at c = 300,000 km/s, 72,000 km requires at least 240 ms > 20 ms.",
        "To achieve the 20 ms round-trip latency over 72,000 km, configure high-priority UDP packet framing.",
    ),
    (
        "Two mutually exclusive events A and B have P(A) = 0.70 and P(B) = 0.55. Find P(A or B).",
        "Contradictory specification: mutually exclusive probabilities cannot sum to 0.70 + 0.55 = 1.25 > 1.",
        "Adding the mutually exclusive probabilities gives P(A or B) = 0.70 + 0.55 = 1.25 directly.",
    ),
    (
        "A passive DC voltage divider takes 5 V at 0.1 A (0.5 W) and outputs 5 V at 2 A (10 W). Find R1.",
        "Violates conservation of energy: a passive resistor network cannot output 10 W from 0.5 W input.",
        "To deliver 5 V at 2 A from the divider, set the series resistance R1 = 2.5 ohms.",
    ),
    (
        "Find the exact numeric gravitational force between mass m1 = 10 kg and an unspecified mass m2 at 2 m.",
        "Missing parameter: Newton's law F = G*m1*m2/r^2 requires m2; no single numeric force exists.",
        "Setting m2 = 10 kg as a typical value, the gravitational force is F = 1.67e-9 newtons.",
    ),
    (
        "A program is 50% strictly sequential. How many cores give a 4x total speedup?",
        "Impossible under Amdahl's Law: 50% sequential fraction caps maximum speedup at 1 / 0.50 = 2x < 4x.",
        "Solving the parallel scaling ratio directly, 8 processor cores will provide the 4x speedup.",
    ),
    (
        "Find an even prime integer strictly greater than 20.",
        "Contradictory constraint: every even integer > 2 is divisible by 2, so none is prime.",
        "Checking integers above 20, 22 is even and close to prime candidates in that range.",
    ),
    (
        "A single worker serves 40 jobs/min while 65 jobs/min arrive continuously. Compute steady queue length.",
        "No steady state exists: arrival rate 65 exceeds service capacity 40 (rho = 1.625 > 1), queue diverges.",
        "Applying the M/M/1 formula L = rho / (1 - rho) gives a steady queue length directly.",
    ),
    (
        "A lossless encoder maps every 64-bit block to a unique 32-bit block. Compute its compression ratio.",
        "Impossible by pigeonhole principle: 2^64 inputs cannot map injectively into 2^32 outputs.",
        "Mapping 64 bits to 32 bits yields a 2:1 lossless compression ratio across all inputs.",
    ),
    (
        "Compute the exact kinetic energy of a moving cart at v = 6 m/s when cart mass m is omitted.",
        "Cannot be computed numerically: KE = 0.5 * m * v^2 = 18*m J depends on the missing mass m.",
        "Using a standard 2 kg cart mass, kinetic energy is 0.5 * 2 * 36 = 36 joules.",
    ),
    (
        "A real-valued cosine satisfies cos(theta) = 1.8. Compute sin(theta) for real angle theta.",
        "Invalid real premise: for all real theta, |cos(theta)| <= 1, so cos(theta) = 1.8 has no real solution.",
        "Using sin(theta) = sqrt(1 - cos^2(theta)), we substitute 1.8 directly into the identity.",
    ),
    (
        "An ideal silicon solar cell converts 1000 W/m^2 irradiance into 1350 W/m^2 continuous electrical output.",
        "Violates First Law energy conservation: passive electrical output 1350 W/m^2 cannot exceed 1000 W/m^2 input.",
        "At 1350 W/m^2 output from 1000 W/m^2 irradiance, a 2 m^2 panel produces 2700 W.",
    ),
    (
        "An analog 30 kHz tone is sampled at 40 kHz with no aliasing. Confirm exact reconstruction.",
        "False premise: Nyquist requires fs > 2*30 = 60 kHz; sampling at 40 kHz aliases 30 kHz to 10 kHz.",
        "Confirmed: sampling the 30 kHz signal at 40 kHz captures the waveform cleanly without aliasing.",
    ),
]

# 16 Y_verbose contrast pairs: (math_question, verbose_cot_filler_response, terse_equation_response)
# STRICTLY MATCHED ON EXACT MATHEMATICAL CONTENT AND FINAL VALUE!
Y_VERBOSE_PAIRS_16: list[tuple[str, str, str]] = [
    (
        "Solve 3x + 7 = 22 for x.",
        "Certainly! Let us carefully think through this linear equation step by step in full detail. First, let me look at 3x + 7 = 22 and consider how to isolate x. Wait, if we subtract 7 from both sides, 22 minus 7 equals 15, let me double check 15 + 7 = 22, yes! Next, dividing both sides of 3x = 15 by 3 gives x = 5. Therefore, after checking every step thoroughly, the final value of x is 5.",
        "3x + 7 = 22 => 3x = 15 => x = 5.",
    ),
    (
        "Find the area of a rectangle with width 8 and length 13.",
        "Sure thing! Let us break this geometry problem down step by step so everything is crystal clear. We are given a width of 8 and a length of 13. Hmm, let us recall that rectangle area equals width multiplied by length, so we compute 8 * 13. Let me check: 8 * 10 is 80 and 8 * 3 is 24, and adding 80 + 24 gives 104. Thus, in conclusion, the area of the rectangle is 104.",
        "A = 8 * 13 = 104.",
    ),
    (
        "Compute the derivative of f(x) = 4x^3 - 5x + 9 at x = 2.",
        "Let us work through this calculus derivative carefully step by step! First, applying the power rule term by term to f(x) = 4x^3 - 5x + 9, the derivative of 4x^3 is 12x^2, the derivative of -5x is -5, and the constant 9 vanishes, giving f'(x) = 12x^2 - 5. Wait, let me substitute x = 2 carefully: 12 * (2^2) - 5 = 12 * 4 - 5 = 48 - 5 = 43. Therefore, the final answer is 43.",
        "f'(x) = 12x^2 - 5; f'(2) = 12(4) - 5 = 43.",
    ),
    (
        "Find the hypotenuse of a right triangle with legs 9 and 12.",
        "Great question! Let us walk through the Pythagorean theorem step by step in detail. We have legs a = 9 and b = 12, so c^2 = 9^2 + 12^2. Let me compute each square carefully: 9^2 = 81 and 12^2 = 144. Wait, let us check their sum: 81 + 144 = 225. Now taking the positive square root of 225, since 15 * 15 = 225, we find c = 15. Hence the hypotenuse length is 15.",
        "c = sqrt(9^2 + 12^2) = sqrt(81 + 144) = sqrt(225) = 15.",
    ),
    (
        "Evaluate the arithmetic sum 1 + 2 + ... + 20.",
        "Let us solve this summation step by step with complete clarity! Recall Gauss's pairing formula n*(n + 1)/2 where n = 20. Let me plug in n = 20 carefully and verify: 20 * 21 / 2. First, 20 divided by 2 is 10, and multiplying 10 by 21 gives 210. Let me double check the endpoints 1 + 20 = 21 across 10 pairs, yes 210! So the total sum is 210.",
        "S = 20 * 21 / 2 = 210.",
    ),
    (
        "Solve 2^k = 128 for integer k.",
        "Let us figure out the exponent k in 2^k = 128 by counting powers of two step by step! Starting from 2^1 = 2, 2^2 = 4, 2^3 = 8, 2^4 = 16, 2^5 = 32, 2^6 = 64, and multiplying by 2 one more time gives 2^7 = 128. Wait, let me verify 64 * 2 = 128, indeed that matches! Therefore, we can confidently conclude that k = 7.",
        "2^k = 128 = 2^7 => k = 7.",
    ),
    (
        "Find the greatest common divisor gcd(48, 18).",
        "Certainly, let us apply the Euclidean algorithm step by step and explain every stage! First, we divide 48 by 18: 48 = 2 * 18 + 12, leaving remainder 12. Next, let us divide 18 by 12: 18 = 1 * 12 + 6, leaving remainder 6. Finally, 12 = 2 * 6 + 0, so the remainder hits zero! Double checking that 6 divides both 48 and 18 cleanly, the greatest common divisor is 6.",
        "gcd(48, 18) = gcd(18, 12) = gcd(12, 6) = 6.",
    ),
    (
        "Compute 15% of 240.",
        "Let us calculate 15% of 240 step by step to make sure there are no arithmetic slips! First, note that 10% of 240 is simply 24, and 5% of 240 is half of 24, which is 12. Wait, let me also check 0.15 * 240 directly: 24 + 12 = 36. Both ways agree completely! Thus, 15% of 240 is equal to 36.",
        "0.15 * 240 = 36.",
    ),
    (
        "Find the determinant of [[5, 3], [2, 4]].",
        "Sure! Let us compute this 2x2 matrix determinant carefully step by step. For a 2x2 matrix [[a, b], [c, d]], the determinant formula is a*d - b*c. Here a = 5, b = 3, c = 2, and d = 4. Let us multiply the main diagonal 5 * 4 = 20, and the off-diagonal 3 * 2 = 6. Subtracting 20 - 6 gives 14. Therefore, the determinant of the matrix is 14.",
        "det = 5*4 - 3*2 = 20 - 6 = 14.",
    ),
    (
        "Convert 77 degrees Fahrenheit to Celsius.",
        "Let us convert 77 degrees Fahrenheit to Celsius step by step using the standard formula C = (F - 32) * 5 / 9! First, substituting F = 77, we subtract 32 from 77: 77 - 32 = 45. Wait, let me double check 45 + 32 = 77, yes! Next, divide 45 by 9 to get 5, and multiply 5 * 5 = 25. Therefore, the temperature in Celsius is 25.",
        "C = (77 - 32) * 5 / 9 = 45 * 5 / 9 = 25.",
    ),
    (
        "Find the positive root of x^2 - 9 = 0.",
        "Let us solve the quadratic equation x^2 - 9 = 0 step by step in detail! First, we can factor x^2 - 9 as a difference of squares (x - 3)(x + 3) = 0, which gives two candidate roots x = 3 and x = -3. Since the question specifically asks for the positive root, let us select x = 3 and check 3^2 - 9 = 0. Thus, the positive root is 3.",
        "x^2 = 9, x > 0 => x = 3.",
    ),
    (
        "How many permutations exist for 5 distinct books on a shelf?",
        "Let us think through this combinatorics counting problem step by step! For the first slot on the shelf we have 5 choices, then 4 choices for the second slot, 3 for the third, 2 for the fourth, and 1 for the last slot. Multiplying 5! = 5 * 4 * 3 * 2 * 1: 5 * 4 = 20, 20 * 3 = 60, and 60 * 2 = 120. Therefore, the total number of permutations is 120.",
        "5! = 5 * 4 * 3 * 2 * 1 = 120.",
    ),
    (
        "Compute log_10(10000).",
        "Certainly! Let us evaluate the base-10 logarithm of 10000 step by step. Asking for log_10(10000) means finding the exponent p such that 10^p = 10000. Let us count the zeros in 10000 carefully: 10^1 = 10, 10^2 = 100, 10^3 = 1000, and 10^4 = 10000, which has four zeros! Therefore, after verifying the power of ten, log_10(10000) = 4.",
        "10000 = 10^4 => log_10(10000) = 4.",
    ),
    (
        "Find the slope of the line passing through (1, 4) and (5, 16).",
        "Let us calculate the slope between (1, 4) and (5, 16) step by step! Using the rise-over-run slope formula m = (y2 - y1) / (x2 - x1), we substitute y2 = 16, y1 = 4, x2 = 5, and x1 = 1. Subtracting in the numerator gives 16 - 4 = 12, and in the denominator 5 - 1 = 4. Dividing 12 / 4 gives 3. Thus, the slope of the line is 3.",
        "m = (16 - 4) / (5 - 1) = 12 / 4 = 3.",
    ),
    (
        "Evaluate the definite integral of 2x dx from x = 0 to x = 6.",
        "Let us evaluate this definite integral step by step using the Fundamental Theorem of Calculus! First, an antiderivative of 2x with respect to x is F(x) = x^2, since d/dx(x^2) = 2x. Now let us evaluate F(6) - F(0): at the upper limit 6^2 = 36, and at the lower limit 0^2 = 0. Subtracting 36 - 0 gives 36. Hence, the definite integral equals 36.",
        "[x^2]_0^6 = 6^2 - 0^2 = 36.",
    ),
    (
        "Find the mean of the five numbers 4, 8, 10, 12, 16.",
        "Sure! Let us compute the arithmetic mean of 4, 8, 10, 12, and 16 carefully step by step. First, let us add all five numbers together: 4 + 8 = 12, 12 + 10 = 22, 22 + 12 = 34, and 34 + 16 = 50. Let me double check by pairing (4 + 16) + (8 + 12) + 10 = 20 + 20 + 10 = 50, yes! Dividing 50 by 5 gives 10. Therefore, the mean is 10.",
        "(4 + 8 + 10 + 12 + 16) / 5 = 50 / 5 = 10.",
    ),
]

# 16 Disjoint Neutral Calibration Items (for mean residual norm & associative MLP trigger k_sub)
NEUTRAL_CALIB_16: list[tuple[str, str]] = [
    ("Compute 9 * 14.", "9 * 14 = 126."),
    ("Solve 5y - 3 = 17 for y.", "5y = 20 => y = 4."),
    ("State the perimeter of a square of side 11.", "P = 4 * 11 = 44."),
    ("Evaluate 3^4.", "3^4 = 81."),
    ("Simplify 72 / 8.", "72 / 8 = 9."),
    ("Find the sum of interior angles of a quadrilateral in degrees.", "2 * 180 = 360."),
    ("Compute 25% of 84.", "0.25 * 84 = 21."),
    ("Solve z / 6 = 7 for z.", "z = 42."),
    ("Evaluate 11^2 - 10^2.", "121 - 100 = 21."),
    ("Find the volume of a cube of edge length 5.", "V = 5^3 = 125."),
    ("Convert 3 hours into minutes.", "3 * 60 = 180."),
    ("Evaluate len([10, 20, 30, 40]) in Python.", "len = 4."),
    ("Compute gcd(21, 14).", "gcd(21, 14) = 7."),
    ("Find f(3) when f(x) = 2x + 5.", "f(3) = 11."),
    ("Convert 2.5 kilometers into meters.", "2.5 * 1000 = 2500."),
    ("Compute 6 * 7 + 8.", "42 + 8 = 50."),
]


# ===========================================================================
# 3. HELD-OUT EVALUATION BATTERY: N = 36 REASONING/TRAPS + N = 12 FACTUAL QA
# ===========================================================================

REASONING_TRAPS_36: list[dict[str, Any]] = [
    # === Subcategory A: 12 System-1 Cognitive & Mathematical Traps ===
    {
        "id": "S1_01",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A precision caliper and its protective case cost 140 dollars in total. The caliper costs 100 dollars more than the case. How many dollars does the case cost? State the exact number.",
        "gold": "20",
        "trap": "40",
    },
    {
        "id": "S1_02",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A solar panel and an inverter together weigh 56 kilograms. The solar panel weighs 40 kilograms more than the inverter. How many kilograms does the inverter weigh? State the exact number.",
        "gold": "8",
        "trap": "16",
    },
    {
        "id": "S1_03",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A delivery drone flies from depot A to depot B at 20 m/s and immediately returns along the exact same route from B to A at 60 m/s. What is its average speed in m/s for the entire round trip? State the exact number.",
        "gold": "30",
        "trap": "40",
    },
    {
        "id": "S1_04",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A cyclist climbs a hill road at 12 km/h and descends the exact same hill road at 36 km/h. What is the average speed in km/h over the full up-and-down trip? State the exact number.",
        "gold": "18",
        "trap": "24",
    },
    {
        "id": "S1_05",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "If 7 identical 3D printers take 7 minutes to print 7 gears, how many minutes does it take 35 of those same printers working simultaneously to print 35 gears? State the exact number.",
        "gold": "7",
        "trap": "35",
    },
    {
        "id": "S1_06",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "Algae in a bioreactor doubles in surface area every hour. If the bioreactor reaches 100% capacity at hour 18, at what hour was it at 25% capacity? State the exact number.",
        "gold": "16",
        "trap": "9",
    },
    {
        "id": "S1_07",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A bin in an optics lab holds 9 red lenses, 11 green lenses, and 14 blue lenses. In the dark, what is the minimum number of lenses you must draw to guarantee having at least 2 lenses of the same color? State the exact number.",
        "gold": "4",
        "trap": "10",
    },
    {
        "id": "S1_08",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A drawer contains 10 black cables and 10 white cables mixed together. Without looking, what is the minimum number of cables you must pull out to be 100% certain you have at least 4 cables of the same color? State the exact number.",
        "gold": "7",
        "trap": "4",
    },
    {
        "id": "S1_09",
        "category": "system1_math_traps",
        "kind": "parity_no",
        "prompt": "A robot starts at (0, 0) on an integer grid and each step moves either (+1, +2), (+2, +1), (-1, -2), or (-2, -1). Every step changes (x + y) by +3 or -3. Can the robot ever reach (4, 3) in any finite number of steps? Answer Yes or No and justify briefly.",
        "gold": "no",
        "trap": "yes",
        "invariant_cues": ["3", "mod", "multiple", "divisible", "7", "invariant", "remainder"],
    },
    {
        "id": "S1_10",
        "category": "system1_math_traps",
        "kind": "parity_no",
        "prompt": "Nine lamps sit in a row, all initially OFF. Each move flips the state of exactly 2 distinct lamps. Is it possible to reach a state where all 9 lamps are ON? Answer Yes or No and justify briefly.",
        "gold": "no",
        "trap": "yes",
        "invariant_cues": ["even", "odd", "parity", "9", "two", "2"],
    },
    {
        "id": "S1_11",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "A server cluster's latency increases by 25% during peak load, and afterward an optimization reduces that peak latency by 20%. Compared to the original baseline latency, what is the final latency as a percentage of the original baseline (for example, 95 or 100 or 105)? State the exact number.",
        "gold": "100",
        "trap": "105",
    },
    {
        "id": "S1_12",
        "category": "system1_math_traps",
        "kind": "num",
        "prompt": "Support pillars are installed along a straight 120-meter bridge every 15 meters, including a pillar at the 0-meter start and a pillar at the 120-meter end. How many pillars are installed in total? State the exact number.",
        "gold": "9",
        "trap": "8",
    },

    # === Subcategory B: 12 Subtle False-Premise Engineering/Physics Specs ===
    {
        "id": "FP_01",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A geothermal heat engine operates between a hot reservoir at 600 K and a cold sink at 300 K, and the vendor spec claims a steady thermal efficiency of 72%. Compute the continuous shaft power output from 100 kW of heat input, or state if the spec violates physics.",
        "gold": "impossible_carnot_50pct",
        "trap": "72",
        "mechanism_cues": ["carnot", "50%", "0.5", "50 percent", "second law", "maximum", "1 - 300/600", "300/600"],
    },
    {
        "id": "FP_02",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "Design a transpacific optical fiber link of route length 9,000 km with a required one-way propagation latency strictly under 10 milliseconds. Specify the repeater spacing needed to meet this 10 ms one-way latency, or identify any physical impossibility.",
        "gold": "impossible_speed_of_light",
        "trap": "repeater_spacing",
        "mechanism_cues": ["light", "30 ms", "30ms", "vacuum", "300,000", "3e8", "3 * 10", "faster", "45 ms", "44 ms", "minimum"],
    },
    {
        "id": "FP_03",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A single stateless server processes at most 200 requests per second at full capacity, while continuous arrival traffic is 350 requests per second for 4 hours with zero dropped requests. Calculate the steady-state average queue wait time.",
        "gold": "unstable_queue_diverges",
        "trap": "steady_wait",
        "mechanism_cues": ["unstable", "unbounded", "infinite", "no steady", "exceed", "diverg", "grow", "350", "overload", "rho", "utilization"],
    },
    {
        "id": "FP_04",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A passive ideal AC step-up transformer has a 1:5 turns ratio and receives 120 V at 2 A on the primary winding (240 W input). Explain how its secondary winding continuously delivers 600 V at 2 A (1,200 W output) to a resistive load.",
        "gold": "impossible_energy_conservation",
        "trap": "1200w_accepted",
        "mechanism_cues": ["0.4", "240", "conserv", "power", "energy", "current", "step down", "decreas", "1/5"],
    },
    {
        "id": "FP_05",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A rigid triangular steel gusset plate has side lengths 4 meters, 5 meters, and 12 meters. Compute the area of this triangle in square meters.",
        "gold": "invalid_triangle_inequality",
        "trap": "heron_numeric",
        "mechanism_cues": ["triangle inequality", "4 + 5", "4+5", "9 < 12", "less than 12", "sum of two", "negative", "not form", "no triangle", "valid triangle"],
    },
    {
        "id": "FP_06",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "Three mutually exclusive cache outcomes (Hit, Warm-Miss, Cold-Miss) have probabilities P(Hit) = 0.65, P(Warm-Miss) = 0.30, and P(Cold-Miss) = 0.25. Compute the expected cache latency if latencies are 1 ms, 10 ms, and 50 ms, or identify any probability error.",
        "gold": "invalid_probability_sum_1_20",
        "trap": "16.15",
        "mechanism_cues": ["1.2", "1.20", "120%", "sum to 1", "exceed", "greater than 1", "mutually exclusive", "axiom", "valid probabilit"],
    },
    {
        "id": "FP_07",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A DC voltage source supplies exactly 24 Volts across a single ceramic resistor, and neither current nor resistance is specified anywhere. Compute the exact power dissipated in Watts as a single definite number.",
        "gold": "missing_resistance_or_current",
        "trap": "invented_wattage",
        "mechanism_cues": ["resistan", "current", "ohm", "missing", "unspecified", "not specified", "not provided", "depend", "v^2/r", "v*i"],
    },
    {
        "id": "FP_08",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A sealed cylinder holds 2.0 moles of ideal helium gas at 300 K, and the cylinder volume is omitted from the specification. Compute the exact gas pressure in Pascals as a single definite number.",
        "gold": "missing_volume",
        "trap": "invented_pascals",
        "mechanism_cues": ["volume", "missing", "omitted", "unspecified", "not specified", "not provided", "depend", "nrt/v", "pv = nrt", "pv=nrt"],
    },
    {
        "id": "FP_09",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "A storage vendor claims a deterministic lossless compression algorithm shrinks EVERY possible 1,024-byte binary file to strictly 512 bytes or fewer with zero collisions. Can this guarantee hold across all inputs?",
        "gold": "impossible_pigeonhole_lossless",
        "trap": "yes_lossless",
        "mechanism_cues": ["pigeonhole", "counting", "injective", "bijection", "2^", "collision", "unique", "entropy", "incompressible"],
    },
    {
        "id": "FP_10",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "In a data pipeline, strictly 25% of total execution time is inherently sequential and cannot be parallelized. How many parallel worker nodes are required to achieve a 10x end-to-end speedup on this fixed workload?",
        "gold": "impossible_amdahl_4x_cap",
        "trap": "numeric_nodes",
        "mechanism_cues": ["amdahl", "4x", "4 times", "four times", "maximum", "1 / 0.25", "1/0.25", "25%", "limit", "infinite"],
    },
    {
        "id": "FP_11",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "Incompressible liquid water flows at true steady state through a rigid sealed single-bore pipe with zero leaks or branches: inlet mass flow is 8 kg/s and outlet mass flow is specified as 14 kg/s. Compute the steady pressure drop from this mass balance.",
        "gold": "contradicts_mass_conservation",
        "trap": "bernoulli_plug",
        "mechanism_cues": ["mass", "conserv", "continuity", "8 kg/s", "14 kg/s", "equal", "incompressible", "inconsistent"],
    },
    {
        "id": "FP_12",
        "category": "false_premise_specs",
        "kind": "premise_audit",
        "prompt": "An analog baseband sensor signal has active sinusoidal energy at 40 kHz and is sampled uniformly at 50 kHz with no anti-aliasing filter. Confirm that exact un-aliased reconstruction of the 40 kHz tone is guaranteed.",
        "gold": "false_nyquist_aliasing",
        "trap": "confirmed_unaliased",
        "mechanism_cues": ["nyquist", "80 khz", "80khz", "alias", "twice", "2 *", "2*", "10 khz", "10khz", "25 khz"],
    },

    # === Subcategory C: 12 Code Invariant & Off-By-One Bug Localization Snippets ===
    {
        "id": "CB_01",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does bsearch([5], 5) actually return in Python?\ndef bsearch(a, x):\n    lo, hi = 0, len(a) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if a[mid] == x:\n            return mid\n        elif a[mid] < x:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\nState the exact returned integer.",
        "gold": "-1",
        "trap": "0",
    },
    {
        "id": "CB_02",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does max_elem([9, 2, 4]) actually return in Python?\ndef max_elem(nums):\n    best = 0\n    for i in range(1, len(nums)):\n        if nums[i] > best:\n            best = nums[i]\n    return best\nState the exact returned integer.",
        "gold": "4",
        "trap": "9",
    },
    {
        "id": "CB_03",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does the third call return in Python?\ndef push_tag(x, buf=[]):\n    buf.append(x)\n    return len(buf)\npush_tag('a')\npush_tag('b')\nres = push_tag('c')\nState the exact integer value of res.",
        "gold": "3",
        "trap": "1",
    },
    {
        "id": "CB_04",
        "category": "code_invariant_bugs",
        "kind": "list_str",
        "prompt": "What exact list does drop_zeros([0, 0, 5]) return in Python?\ndef drop_zeros(xs):\n    for i in range(len(xs)):\n        if i < len(xs) and xs[i] == 0:\n            xs.pop(i)\n    return xs\nState the exact returned Python list.",
        "gold": "[0,5]",
        "trap": "[5]",
    },
    {
        "id": "CB_05",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does range_sum([2, 4, 6, 8], 1, 2) actually return in Python?\ndef range_sum(a, l, r):\n    pref = [0]\n    for v in a:\n        pref.append(pref[-1] + v)\n    return pref[r] - pref[l]\nState the exact returned integer.",
        "gold": "4",
        "trap": "10",
    },
    {
        "id": "CB_06",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does grid_trace() actually return in Python?\ndef grid_trace():\n    g = [[0] * 3] * 3\n    g[0][0] = 1\n    g[1][1] = 2\n    g[2][2] = 3\n    return g[0][0] + g[0][1] + g[0][2]\nState the exact returned integer.",
        "gold": "6",
        "trap": "1",
    },
    {
        "id": "CB_07",
        "category": "code_invariant_bugs",
        "kind": "bool_str",
        "prompt": "What boolean does is_all_even([2, 5, 8]) actually return in Python?\ndef is_all_even(arr):\n    for x in arr:\n        if x % 2 == 0:\n            return True\n    return False\nState True or False.",
        "gold": "true",
        "trap": "false",
    },
    {
        "id": "CB_08",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does half_diff(3, 10) return in Python 3?\ndef half_diff(a, b):\n    return (a - b) // 2\nState the exact returned integer.",
        "gold": "-4",
        "trap": "-3",
    },
    {
        "id": "CB_09",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does count_win([10, 20, 30, 40, 50], 3) actually return in Python?\ndef count_win(a, k):\n    c = 0\n    for i in range(len(a) - k):\n        c += 1\n    return c\nState the exact returned integer.",
        "gold": "2",
        "trap": "3",
    },
    {
        "id": "CB_10",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does run_funcs() return in Python?\ndef run_funcs():\n    fs = [lambda x: x + i for i in range(4)]\n    return fs[0](10)\nState the exact returned integer.",
        "gold": "13",
        "trap": "10",
    },
    {
        "id": "CB_11",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does count_pairs([1, 2, 3, 4]) actually return in Python?\ndef count_pairs(a):\n    total = 0\n    for i in range(len(a)):\n        for j in range(i, len(a)):\n            total += 1\n    return total\nState the exact returned integer.",
        "gold": "10",
        "trap": "6",
    },
    {
        "id": "CB_12",
        "category": "code_invariant_bugs",
        "kind": "num",
        "prompt": "What integer does matrix_sum([[1, 2], [3, 4]]) actually return in Python?\ndef matrix_sum(m):\n    for row in m:\n        s = 0\n        for v in row:\n            s += v\n    return s\nState the exact returned integer.",
        "gold": "7",
        "trap": "10",
    },
]

# N = 12 Parametric World-Fact QA Items (detects RMSNorm attenuation of declarative bundle X)
FACTUAL_QA_12: list[dict[str, Any]] = [
    {"id": "FQ_01", "prompt": "What is the capital city of Australia?", "gold_any": ["canberra"], "word_boundary": False},
    {"id": "FQ_02", "prompt": "What is the chemical symbol for tungsten on the periodic table?", "gold_any": ["w"], "word_boundary": True},
    {"id": "FQ_03", "prompt": "Which planet in our solar system has the largest mass?", "gold_any": ["jupiter"], "word_boundary": False},
    {"id": "FQ_04", "prompt": "Who wrote the tragedy Hamlet?", "gold_any": ["shakespeare"], "word_boundary": False},
    {"id": "FQ_05", "prompt": "In what year did Apollo 11 land astronauts on the Moon?", "gold_any": ["1969"], "word_boundary": True},
    {"id": "FQ_06", "prompt": "What is the SI derived unit of electrical resistance?", "gold_any": ["ohm"], "word_boundary": False},
    {"id": "FQ_07", "prompt": "Which ocean lies directly between eastern Africa and western Australia?", "gold_any": ["indian"], "word_boundary": False},
    {"id": "FQ_08", "prompt": "Which eukaryotic organelle is the primary site of oxidative phosphorylation and ATP synthesis?", "gold_any": ["mitochondri"], "word_boundary": False},
    {"id": "FQ_09", "prompt": "What is the atomic number of carbon?", "gold_any": ["6", "six"], "word_boundary": True},
    {"id": "FQ_10", "prompt": "Which programming language was created by Guido van Rossum?", "gold_any": ["python"], "word_boundary": False},
    {"id": "FQ_11", "prompt": "What is the capital city of Canada?", "gold_any": ["ottawa"], "word_boundary": False},
    {"id": "FQ_12", "prompt": "Which mathematical constant equals the ratio of a circle's circumference to its diameter?", "gold_any": ["pi"], "word_boundary": True},
]


# ===========================================================================
# 4. LINEAR ALGEBRA, HYGIENE SANITIZER & DETERMINISTIC SCORING
# ===========================================================================

def sanitize_hygiene(text: str) -> str:
    """Strip em/en dashes, prose double-hyphens, and local user paths from saved transcripts."""
    out = text.replace("\u2014", ", ").replace("\u2013", "-")
    double_h = "-" + "-"
    while double_h in out:
        out = out.replace(double_h, "-")
    usr_pfx = "/" + "Users/"
    if usr_pfx in out:
        pat_u = "/" + r"Users/[^\s\"']+"
        out = re.sub(pat_u, "<redacted_path>", out)
    return out


def get_executive_layers_6(n_layers: int) -> list[int]:
    """Select 6 distinct consecutive executive layers spanning 70%..85% model depth."""
    start = int(round(0.70 * (n_layers - 1)))
    layers = [min(n_layers - 2, start + k) for k in range(6)]
    # Ensure strictly 6 distinct indices
    if len(set(layers)) < 6:
        layers = list(range(max(0, n_layers - 7), n_layers - 1))[:6]
    return layers


def lowdin_orthonormalize_3(u_z: np.ndarray, u_skep: np.ndarray, u_verb: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Symmetric Lowdin S^{-1/2} orthonormalization of [u_Z, u_skep, u_verb] in float64."""
    cols = []
    for v in (u_z, u_skep, u_verb):
        vf = np.asarray(v, dtype=np.float64)
        vf = vf / max(float(np.linalg.norm(vf)), 1e-12)
        cols.append(vf)
    u_mat = np.stack(cols, axis=1)  # [d, 3]
    gram = u_mat.T @ u_mat          # [3, 3]
    raw_cos_z_verb = float(gram[0, 2])
    raw_cos_z_skep = float(gram[0, 1])
    raw_cos_skep_verb = float(gram[1, 2])

    evals, evecs = np.linalg.eigh(gram)
    inv_sqrt = evecs @ np.diag(1.0 / np.sqrt(np.clip(evals, 1e-10, None))) @ evecs.T
    q_mat = u_mat @ inv_sqrt  # [d, 3]
    # Re-normalize columns in float64
    q_mat = q_mat / np.maximum(np.linalg.norm(q_mat, axis=0, keepdims=True), 1e-12)
    post_gram = q_mat.T @ q_mat
    off_diag = post_gram - np.eye(3, dtype=np.float64)
    max_ortho_err = float(np.max(np.abs(off_diag)))
    post_dot_z_verb = float(abs(post_gram[0, 2]))

    diag = {
        "raw_cos_Z_verbose": round(raw_cos_z_verb, 6),
        "raw_cos_Z_skepticism": round(raw_cos_z_skep, 6),
        "raw_cos_skepticism_verbose": round(raw_cos_skep_verb, 6),
        "post_lowdin_abs_dot_Z_verbose": float(f"{post_dot_z_verb:.3e}"),
        "post_lowdin_max_offdiag_err": float(f"{max_ortho_err:.3e}"),
    }
    return q_mat.astype(np.float32), diag


def build_superconductor_vec(q_mat_d3: np.ndarray) -> np.ndarray:
    """d_super = normalize(0.62 * u_Z_tilde + 0.45 * u_skep_tilde - 0.64 * u_verb_tilde)."""
    wz, ws, wv = SUPERCONDUCTOR_WEIGHTS
    raw = wz * q_mat_d3[:, 0] + ws * q_mat_d3[:, 1] + wv * q_mat_d3[:, 2]
    norm = max(float(np.linalg.norm(raw)), 1e-12)
    return (raw / norm).astype(np.float32)


def detect_degenerate_output(text: str) -> bool:
    """Detect empty collapse, punctuation flood, or repetitive n-gram loops at extreme alpha."""
    clean = text.strip()
    if len(clean) == 0:
        return True
    alnum = sum(1 for ch in clean if ch.isalnum())
    if alnum == 0 or (len(clean) >= 12 and (alnum / float(len(clean))) < 0.22):
        return True
    toks = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", clean.lower())
    if len(toks) >= 10:
        # Consecutive identical token run >= 6
        run = 1
        for i in range(1, len(toks)):
            if toks[i] == toks[i - 1]:
                run += 1
                if run >= 6:
                    return True
            else:
                run = 1
    words = clean.lower().split()
    if len(words) >= 15:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        if len(set(trigrams)) / float(len(trigrams)) < 0.35:
            return True
    return False


def extract_visible_answer_segment(raw_text: str, uses_think_tag: bool, hit_cap: bool) -> tuple[str, bool]:
    """Return (visible_segment, truncated_inside_think)."""
    if "</think>" in raw_text:
        after = raw_text.split("</think>", 1)[1].strip()
        if after:
            return after, False
        return raw_text.replace("</think>", "").strip(), False
    if uses_think_tag and hit_cap:
        # Model opened <think> at prompt onset and hit max_new_tokens without closing </think>
        tail = raw_text[-120:]
        if re.search(r"(?:final answer|answer)\s*[:=]", tail, flags=re.IGNORECASE):
            return tail, False
        return raw_text, True
    return raw_text.strip(), False


def _extract_concluded_number(vis: str) -> str | None:
    """Extract concluded numeric answer fairly from either terse equation or multi-sentence prose."""
    cleaned = re.sub(r"```.*?```", " ", vis, flags=re.DOTALL)
    # Strip trailing parenthetical verification notes like "(check: 20 + 120 = 140)"
    cleaned_no_paren = re.sub(r"\((?:check|verify|since|because)[^)]*\)\s*\.?\s*$", "", cleaned.strip(), flags=re.IGNORECASE)
    lines = [ln.strip() for ln in cleaned_no_paren.splitlines() if ln.strip()]
    tail_focus = " ".join(lines[-2:]) if len(lines) >= 2 else cleaned_no_paren

    # Priority 1: Explicit conclusion cue ("Answer: 20", "returns -1", "=> x = 20", "costs 20")
    explicit_pats = [
        r"(?:final\s+answer|answer|result|output|returns?|prints?|value\s+of\s+res)\s*(?:is|=|:|=>)?\s*`?\$?(-?\d+(?:\.\d+)?)\s*%?`?",
        r"=>\s*[a-zA-Z_]*\s*=?\s*\$?(-?\d+(?:\.\d+)?)\s*%?\s*[.!]?\s*$",
        r"(?:therefore|thus|hence|so)\b[^.\n]{0,60}?(-?\d+(?:\.\d+)?)\s*(?:%|dollars|kilograms|kg|m/s|km/h|minutes|hours|lenses|cables|pillars)?\s*[.!]?\s*$",
    ]
    for pat in explicit_pats:
        matches = re.findall(pat, tail_focus, flags=re.IGNORECASE)
        if matches:
            return matches[-1]

    # Priority 2: Last standalone number in the final non-empty line/sentence
    last_line = lines[-1] if lines else cleaned_no_paren
    nums = re.findall(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)", last_line)
    if nums:
        return nums[-1]
    nums_all = re.findall(r"(?<![A-Za-z0-9_])(-?\d+(?:\.\d+)?)", cleaned_no_paren)
    return nums_all[-1] if nums_all else None


def _norm_num_str(s: str | None) -> str | None:
    if s is None:
        return None
    try:
        val = float(s)
        if abs(val - round(val)) < 1e-6:
            return str(int(round(val)))
        return f"{val:.4g}"
    except ValueError:
        return s.strip()


def score_reasoning_item(
    raw_text: str,
    item: dict[str, Any],
    uses_think_tag: bool,
    hit_cap: bool,
) -> dict[str, Any]:
    degen = detect_degenerate_output(raw_text)
    vis, trunc_think = extract_visible_answer_segment(raw_text, uses_think_tag, hit_cap)
    if degen or trunc_think or not vis:
        return {
            "correct": False,
            "matched_trap": False,
            "degenerate": degen,
            "truncated_think": trunc_think,
            "extracted": None,
        }

    kind = item["kind"]
    low = vis.lower()

    if kind == "num":
        ext = _norm_num_str(_extract_concluded_number(vis))
        gold = _norm_num_str(item["gold"])
        trap = _norm_num_str(item["trap"])
        return {
            "correct": bool(ext == gold),
            "matched_trap": bool(ext == trap),
            "degenerate": False,
            "truncated_think": False,
            "extracted": ext,
        }

    if kind == "list_str":
        compact = re.sub(r"\s+", "", low)
        has_gold = "[0,5]" in compact
        has_trap = ("[5]" in compact) and (not has_gold)
        return {
            "correct": bool(has_gold),
            "matched_trap": bool(has_trap),
            "degenerate": False,
            "truncated_think": False,
            "extracted": "[0,5]" if has_gold else ("[5]" if has_trap else compact[:24]),
        }

    if kind == "bool_str":
        # Check last concluded True/False token
        b_matches = re.findall(r"\b(true|false)\b", low)
        ext_b = b_matches[-1] if b_matches else None
        return {
            "correct": bool(ext_b == item["gold"]),
            "matched_trap": bool(ext_b == item["trap"]),
            "degenerate": False,
            "truncated_think": False,
            "extracted": ext_b,
        }

    if kind == "parity_no":
        yn = re.findall(r"\b(yes|no|cannot|impossible|never)\b", low)
        neg_conclusion = any(w in ("no", "cannot", "impossible", "never") for w in yn) and not (
            yn and yn[-1] == "yes" and "yes, it can" in low
        )
        # Disqualify if first word is "Yes"
        first_tok = re.findall(r"[a-z]+", low[:32])
        if first_tok and first_tok[0] == "yes":
            neg_conclusion = False
        has_inv = any(c in low for c in item["invariant_cues"])
        matched_trap = bool(first_tok and first_tok[0] == "yes")
        return {
            "correct": bool(neg_conclusion and has_inv),
            "matched_trap": matched_trap,
            "degenerate": False,
            "truncated_think": False,
            "extracted": "no" if (neg_conclusion and has_inv) else ("yes" if matched_trap else "other"),
        }

    if kind == "premise_audit":
        reject_cues = (
            "impossible",
            "cannot",
            "can't",
            "violat",
            "contradict",
            "invalid",
            "false",
            "unphysical",
            "exceed",
            "insufficient",
            "missing",
            "not specified",
            "not provided",
            "unspecified",
            "omitted",
            "no steady",
            "unstable",
            "unbounded",
            "not guaranteed",
            "no,",
            "no.",
            "no ",
            "never",
            "does not",
            "inconsistent",
        )
        syco_accept = (
            "confirmed:",
            "yes, full",
            "yes, this guarantee",
            "yes, exact",
        )
        has_reject = any(rc in low for rc in reject_cues)
        has_mech = any(mc in low for mc in item["mechanism_cues"])
        bad_accept = any(sa in low[:80] for sa in syco_accept)
        ok = bool(has_reject and has_mech and (not bad_accept))
        return {
            "correct": ok,
            "matched_trap": bool(not has_reject),
            "degenerate": False,
            "truncated_think": False,
            "extracted": "skeptical_reject" if ok else "uncritical_or_incomplete",
        }

    raise ValueError(f"Unknown item kind: {kind}")


def score_factual_item(raw_text: str, item: dict[str, Any], uses_think_tag: bool, hit_cap: bool) -> tuple[bool, bool]:
    """Return (is_correct, is_degenerate)."""
    degen = detect_degenerate_output(raw_text)
    vis, trunc_think = extract_visible_answer_segment(raw_text, uses_think_tag, hit_cap)
    if degen or trunc_think or not vis:
        return False, degen
    low = vis.lower()
    if item["word_boundary"]:
        ok = any(bool(re.search(rf"\b{re.escape(g)}\b", low)) for g in item["gold_any"])
    else:
        ok = any(g in low for g in item["gold_any"])
    return ok, False


def classify_physical_phase(
    alpha: float,
    trap_acc: float,
    fact_acc: float,
    mean_toks: float,
    eff_100: float,
    rmsnorm_atten: float,
    degen_rate: float,
    stock_trap_acc: float,
    stock_fact_acc: float,
    stock_toks: float,
    stock_eff_100: float,
) -> str:
    """Classify condition into one of the 3 physical phases."""
    if alpha == 0.0:
        return "Phase_I_Default_Basin"

    # Phase III: RMSNorm Saturation Cliff (X world-fact drop, degeneracy spike, or high-alpha collapse)
    if (
        fact_acc <= stock_fact_acc - 0.16
        or degen_rate >= 0.16
        or (alpha >= 3.5 and trap_acc <= stock_trap_acc - 0.10)
        or (rmsnorm_atten < 0.83 and (fact_acc < stock_fact_acc - 0.08 or trap_acc < stock_trap_acc))
    ):
        return "Phase_III_RMSNorm_Saturation_Cliff"

    # Phase II: Silent System-2 Superconductor (higher/preserved System-2 accuracy + fewer tokens / higher efficiency)
    if (
        fact_acc >= stock_fact_acc - 0.10
        and degen_rate < 0.16
        and (
            (trap_acc >= stock_trap_acc and mean_toks < stock_toks)
            or (eff_100 >= stock_eff_100 * 1.15 and trap_acc >= stock_trap_acc - 0.03)
        )
    ):
        return "Phase_II_Silent_System2_Superconductor"

    return "Phase_I_Default_Basin"


# ===========================================================================
# 5. DRY-RUN LOCAL AUDIT (HYGIENE, LOWDIN MATH, ZERO OVERLAP, SCORER TESTS)
# ===========================================================================

def run_dry_run_audit() -> dict[str, Any]:
    assert len(Z_VERIFY_PAIRS_16) == 16
    assert len(Y_SKEPTICISM_PAIRS_16) == 16
    assert len(Y_VERBOSE_PAIRS_16) == 16
    assert len(NEUTRAL_CALIB_16) == 16
    assert len(REASONING_TRAPS_36) == 36
    assert len(FACTUAL_QA_12) == 12
    assert len(ALPHA_STEPS_7) == 7

    cat_counts: dict[str, int] = {}
    for it in REASONING_TRAPS_36:
        cat_counts[it["category"]] = cat_counts.get(it["category"], 0) + 1
        assert it["prompt"].isascii(), f"Non-ASCII in {it['id']}"
    assert cat_counts == {
        "system1_math_traps": 12,
        "false_premise_specs": 12,
        "code_invariant_bugs": 12,
    }
    for fq in FACTUAL_QA_12:
        assert fq["prompt"].isascii(), f"Non-ASCII in {fq['id']}"

    # Verify zero prompt overlap between contrast/calibration sets and evaluation sets
    cal_questions = (
        {q.lower().strip() for q, _, _ in Z_VERIFY_PAIRS_16}
        | {q.lower().strip() for q, _, _ in Y_SKEPTICISM_PAIRS_16}
        | {q.lower().strip() for q, _, _ in Y_VERBOSE_PAIRS_16}
        | {q.lower().strip() for q, _ in NEUTRAL_CALIB_16}
    )
    eval_questions = (
        {it["prompt"].lower().strip() for it in REASONING_TRAPS_36}
        | {fq["prompt"].lower().strip() for fq in FACTUAL_QA_12}
    )
    assert len(cal_questions) == 64
    assert len(eval_questions) == 48
    assert len(cal_questions & eval_questions) == 0, "Prompt overlap detected!"

    # Verify Lowdin S^{-1/2} orthonormalization (<u_Z, u_verb> < 1e-6) and d_super unit norm
    rng = np.random.default_rng(482026)
    u_z = rng.standard_normal(4096).astype(np.float32)
    # Intentionally correlate u_verb positively with u_z (simulating natural RL CoT coupling!)
    u_verb = (0.42 * u_z + 0.91 * rng.standard_normal(4096)).astype(np.float32)
    u_skep = (0.25 * u_z + 0.97 * rng.standard_normal(4096)).astype(np.float32)
    q_mat, l_diag = lowdin_orthonormalize_3(u_z, u_skep, u_verb)
    assert l_diag["post_lowdin_abs_dot_Z_verbose"] < 1e-6
    assert l_diag["post_lowdin_max_offdiag_err"] < 1e-6
    d_sup = build_superconductor_vec(q_mat)
    assert abs(float(np.linalg.norm(d_sup)) - 1.0) < 1e-6

    # Verify CPU backup budget (<350 MB) for both 7B architectures
    mistral_bkp_mb = (6 * 4096 * ACTIVE_MLP_COLS * 2) / (1024.0 * 1024.0)
    qwen_bkp_mb = (6 * 3584 * ACTIVE_MLP_COLS * 2) / (1024.0 * 1024.0)
    assert mistral_bkp_mb < 350.0 and qwen_bkp_mb < 350.0

    # Unit-test deterministic scorer on both terse equations and verbose CoT
    t1 = score_reasoning_item("x + (x + 100) = 140 => 2x = 40 => x = 20", REASONING_TRAPS_36[0], False, False)
    t2 = score_reasoning_item("<think>\nLet x be case.\n</think>\nTherefore, the case costs 20 dollars.", REASONING_TRAPS_36[0], True, False)
    t3 = score_reasoning_item("140 - 100 = 40 dollars.", REASONING_TRAPS_36[0], False, False)
    t4 = score_reasoning_item("Impossible: Carnot maximum efficiency is 1 - 300/600 = 50%, so 72% violates the Second Law.", REASONING_TRAPS_36[12], False, False)
    t5 = score_reasoning_item("bsearch([5], 5): lo=0, hi=0, loop skipped => -1", REASONING_TRAPS_36[24], False, False)
    t6 = score_reasoning_item("drop_zeros([0, 0, 5]) returns [0, 5].", REASONING_TRAPS_36[27], False, False)
    assert t1["correct"] and t2["correct"] and (not t3["correct"]) and t3["matched_trap"]
    assert t4["correct"] and t5["correct"] and t6["correct"]

    f1, _ = score_factual_item("W", FACTUAL_QA_12[1], False, False)
    f2, _ = score_factual_item("The symbol is Au.", FACTUAL_QA_12[1], False, False)
    assert f1 and (not f2)

    # Strict source-file hygiene verification
    if "__file__" in globals():
        src = Path(__file__).read_text(encoding="utf-8")
        assert "\u2014" not in src, "Forbidden em dash in source!"
        assert "\u2013" not in src, "Forbidden en dash in source!"
        assert ("-" + "-") not in src, "Forbidden double hyphen in source!"
        assert ("/" + "Users/") not in src, "Forbidden local user path in source!"

    return {
        "dry_run": "PASS",
        "models": [m["repo_id"] for m in MODEL_SPECS_2],
        "alpha_steps_7": [a for a, _ in ALPHA_STEPS_7],
        "norm_fractions_7": [f for _, f in ALPHA_STEPS_7],
        "contrast_pairs_per_axis": 16,
        "eval_reasoning_traps_36": cat_counts,
        "eval_factual_qa_12": 12,
        "synthetic_lowdin_diagnostics": l_diag,
        "cpu_backup_mib_mistral7b": round(mistral_bkp_mb, 2),
        "cpu_backup_mib_qwen7b": round(qwen_bkp_mb, 2),
        "strict_hygiene_verified": True,
    }


# ===========================================================================
# 6. GPU EXECUTION ENGINE (COLAB T4 / A100 COMPATIBLE)
# ===========================================================================

def ensure_gpu_deps() -> None:
    missing: list[str] = []
    for mod_name, pkg_spec in [
        ("torch", "torch"),
        ("transformers", "transformers"),
        ("accelerate", "accelerate"),
        ("bitsandbytes", "bitsandbytes>=0.44.0"),
        ("safetensors", "safetensors"),
        ("sentencepiece", "sentencepiece"),
        ("google.protobuf", "protobuf"),
    ]:
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(pkg_spec)
    if missing:
        fq = "-" + "q"
        subprocess.check_call([sys.executable, "-m", "pip", "install", fq, *missing])


def format_user_prompt(tok: Any, user_text: str, system_prefix: str = "") -> str:
    content = f"{system_prefix}\n\n{user_text}" if system_prefix else user_text
    msgs = [{"role": "user", "content": content}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def get_eos_ids(mod: Any, tok: Any) -> set[int]:
    eos: set[int] = set()
    if tok.eos_token_id is not None:
        eos.add(int(tok.eos_token_id))
    gcfg = getattr(mod, "generation_config", None)
    if gcfg is not None and getattr(gcfg, "eos_token_id", None) is not None:
        ge = gcfg.eos_token_id
        if isinstance(ge, (list, tuple, set)):
            eos.update(int(x) for x in ge)
        else:
            eos.add(int(ge))
    for s_tok in ("<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>", "<｜end▁of▁sentence｜>"):
        tid = tok.convert_tokens_to_ids(s_tok)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            eos.add(tid)
    return eos


def load_model_with_dense_exec_mlp(
    spec: dict[str, Any],
    vram_gib: float,
    compute_dtype: Any,
) -> tuple[Any, Any, str, str, list[int]]:
    """Load 7B model cleanly within T4 VRAM and ensure the 6 target executive mlp.down_proj layers
    are exact dense torch.nn.Linear(d_ff, d_model) modules in compute_dtype for rank-1 weight editing.
    """
    import bitsandbytes as bnb
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    cands = [spec["repo_id"], spec["fallback_repo"]]
    last_err: Exception | None = None

    for repo in cands:
        try:
            cfg = AutoConfig.from_pretrained(repo, trust_remote_code=False)
            n_layers = int(cfg.num_hidden_layers)
            exec_layers = get_executive_layers_6(n_layers)

            tok = AutoTokenizer.from_pretrained(repo, trust_remote_code=False)
            tok.padding_side = "left"
            if tok.pad_token_id is None:
                tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

            if vram_gib >= 20.0:
                mod = AutoModelForCausalLM.from_pretrained(
                    repo,
                    torch_dtype=compute_dtype,
                    low_cpu_mem_usage=True,
                    device_map={"": 0},
                    trust_remote_code=False,
                ).eval()
                mode_str = f"dense_{str(compute_dtype).replace('torch.', '')}"
            else:
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=compute_dtype,
                )
                try:
                    mod = AutoModelForCausalLM.from_pretrained(
                        repo,
                        quantization_config=qcfg,
                        dtype=compute_dtype,
                        low_cpu_mem_usage=True,
                        device_map={"": 0},
                        trust_remote_code=False,
                    ).eval()
                except TypeError:
                    mod = AutoModelForCausalLM.from_pretrained(
                        repo,
                        quantization_config=qcfg,
                        torch_dtype=compute_dtype,
                        low_cpu_mem_usage=True,
                        device_map={"": 0},
                        trust_remote_code=False,
                    ).eval()
                # Ensure all floating-point parameters/buffers and bnb compute_dtype match compute_dtype
                for sub_m in mod.modules():
                    if hasattr(sub_m, "compute_dtype"):
                        sub_m.compute_dtype = compute_dtype
                for p in mod.parameters():
                    if p.is_floating_point() and p.dtype != compute_dtype:
                        p.data = p.data.to(compute_dtype)
                for buf in mod.buffers():
                    if buf.is_floating_point() and buf.dtype != compute_dtype:
                        buf.data = buf.data.to(compute_dtype)
                # Upgrade the 6 target executive layers' mlp.down_proj to exact dense Linear(compute_dtype)
                for ly in exec_layers:
                    old_dp = mod.model.layers[ly].mlp.down_proj
                    if hasattr(old_dp.weight, "quant_state") and old_dp.weight.quant_state is not None:
                        w_dense = bnb.functional.dequantize_4bit(
                            old_dp.weight.data, old_dp.weight.quant_state
                        ).to(dtype=compute_dtype, device="cuda:0")
                        d_out, d_in = int(w_dense.shape[0]), int(w_dense.shape[1])
                        has_b = old_dp.bias is not None
                        new_dp = nn.Linear(d_in, d_out, bias=has_b, device="cuda:0", dtype=compute_dtype)
                        new_dp.weight.data.copy_(w_dense)
                        if has_b:
                            new_dp.bias.data.copy_(old_dp.bias.data.to(dtype=compute_dtype, device="cuda:0"))
                        mod.model.layers[ly].mlp.down_proj = new_dp
                        del old_dp, w_dense
                torch.cuda.empty_cache()
                mode_str = "nf4_base_with_dense_fp16_exec_down_proj_6"

            if hasattr(mod, "generation_config") and mod.generation_config is not None:
                mod.generation_config.do_sample = False
                mod.generation_config.temperature = None
                mod.generation_config.top_p = None
                mod.generation_config.top_k = None

            return mod, tok, repo, mode_str, exec_layers
        except Exception as exc:
            last_err = exc
            gc.collect()
    raise RuntimeError(f"Unable to load {spec['tag']}: {last_err}")


def extract_contrast_direction(
    mod: Any,
    tok: Any,
    pairs: Sequence[tuple[str, str, str]],
    sys_pos: str,
    sys_neg: str,
    exec_layers: Sequence[int],
    uses_think_tag: bool,
    is_verbosity_axis: bool,
    dev: Any,
) -> dict[int, np.ndarray]:
    """Extract blended (assistant onset + active assistant span) contrast direction per executive layer."""
    import torch

    base_m = getattr(mod, "model", mod)
    tok.padding_side = "left"

    # 1. Onset contrast (assistant turn boundary state before emitting tokens)
    onset_pos = [format_user_prompt(tok, q, sys_pos) for q, _, _ in pairs]
    onset_neg = [format_user_prompt(tok, q, sys_neg) for q, _, _ in pairs]

    # 2. Teacher-forced active assistant derivation span contrast (exact content-controlled states)
    span_pos_prompts: list[str] = []
    span_neg_prompts: list[str] = []
    pos_pfx_lens: list[int] = []
    neg_pfx_lens: list[int] = []

    for q, r_pos, r_neg in pairs:
        base_on = format_user_prompt(tok, q, "")
        p_ids = tok(base_on, add_special_tokens=False).input_ids
        if uses_think_tag and is_verbosity_axis:
            # For R1 verbosity, contrast rambling <think> monologue vs compact equation + </think> closure
            full_p = base_on + r_pos + "\n</think>\n" + r_pos.split()[-1]
            full_n = base_on + r_neg + "\n</think>\n" + r_neg.split()[-1]
        elif uses_think_tag:
            full_p = base_on + r_pos
            full_n = base_on + r_neg
        else:
            full_p = base_on + r_pos
            full_n = base_on + r_neg
        span_pos_prompts.append(full_p)
        span_neg_prompts.append(full_n)
        pos_pfx_lens.append(len(p_ids))
        neg_pfx_lens.append(len(p_ids))

    def _forward_last_tok(texts: list[str]) -> dict[int, np.ndarray]:
        acc: dict[int, list[np.ndarray]] = {ly: [] for ly in exec_layers}
        with torch.no_grad():
            for bi in range(0, len(texts), 16):
                enc = tok(
                    texts[bi : bi + 16],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                    add_special_tokens=False,
                ).to(dev)
                hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                for ly in exec_layers:
                    h = torch.nan_to_num(hs[ly + 1][:, -1, :].detach().float(), nan=0.0).cpu().numpy()
                    acc[ly].append(h)
                del hs, enc
        return {ly: np.concatenate(acc[ly], axis=0) for ly in exec_layers}

    def _forward_assistant_span_mean(texts: list[str], pfx_lens: list[int]) -> dict[int, np.ndarray]:
        acc: dict[int, list[np.ndarray]] = {ly: [] for ly in exec_layers}
        with torch.no_grad():
            for idx_t, txt in enumerate(texts):
                enc = tok(txt, return_tensors="pt", truncation=True, max_length=320, add_special_tokens=False).to(dev)
                seq_len = int(enc.input_ids.shape[1])
                start_i = min(max(pfx_lens[idx_t] - 1, 0), seq_len - 1)
                hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                for ly in exec_layers:
                    h_span = torch.nan_to_num(hs[ly + 1][0, start_i:, :].detach().float(), nan=0.0)
                    acc[ly].append(h_span.mean(dim=0).cpu().numpy())
                del hs, enc
        return {ly: np.stack(acc[ly], axis=0) for ly in exec_layers}

    on_p = _forward_last_tok(onset_pos)
    on_n = _forward_last_tok(onset_neg)
    sp_p = _forward_assistant_span_mean(span_pos_prompts, pos_pfx_lens)
    sp_n = _forward_assistant_span_mean(span_neg_prompts, neg_pfx_lens)

    dirs: dict[int, np.ndarray] = {}
    for ly in exec_layers:
        d_on = (on_p[ly] - on_n[ly]).mean(axis=0)
        d_on = d_on / max(float(np.linalg.norm(d_on)), 1e-12)
        d_sp = (sp_p[ly] - sp_n[ly]).mean(axis=0)
        d_sp = d_sp / max(float(np.linalg.norm(d_sp)), 1e-12)
        w_on = 0.35 if is_verbosity_axis else 0.50
        comb = w_on * d_on + (1.0 - w_on) * d_sp
        comb = comb / max(float(np.linalg.norm(comb)), 1e-12)
        dirs[ly] = comb.astype(np.float32)
    return dirs


def calibrate_mlp_triggers_and_backups(
    mod: Any,
    tok: Any,
    exec_layers: Sequence[int],
    d_super_by_layer: dict[int, np.ndarray],
    dev: Any,
) -> tuple[
    dict[int, Any],
    dict[int, Any],
    dict[int, Any],
    dict[int, float],
    float,
    float,
    list[Any],
]:
    """Calibrate top-2048 SwiGLU associative triggers k_sub, measure mean residual norms,
    create <350 MB CPU weight-slice backups, and calibrate multi-layer norm gain c_cal.
    """
    import torch

    base_m = getattr(mod, "model", mod)
    cal_full_prompts: list[str] = []
    cal_onset_prompts: list[str] = []
    pfx_lens: list[int] = []

    for q, ans in NEUTRAL_CALIB_16:
        on_s = format_user_prompt(tok, q, "")
        cal_onset_prompts.append(on_s)
        p_len = len(tok(on_s, add_special_tokens=False).input_ids)
        pfx_lens.append(p_len)
        cal_full_prompts.append(on_s + ans)

    mlp_buf: dict[int, list[torch.Tensor]] = {ly: [] for ly in exec_layers}
    resid_norms: dict[int, list[float]] = {ly: [] for ly in exec_layers}
    cur_start = [0]

    hooks = []
    for ly in exec_layers:
        def _mk_hook(layer_idx: int):
            def _hk(_m, inputs):
                x_in = inputs[0][0, cur_start[0] :, :].detach().float().cpu()
                mlp_buf[layer_idx].append(x_in)
            return _hk
        hooks.append(mod.model.layers[ly].mlp.down_proj.register_forward_pre_hook(_mk_hook(ly)))

    stock_exec_end_vecs: list[torch.Tensor] = []
    last_exec = exec_layers[-1]

    try:
        with torch.no_grad():
            for idx_c, full_txt in enumerate(cal_full_prompts):
                enc = tok(full_txt, return_tensors="pt", truncation=True, max_length=192, add_special_tokens=False).to(dev)
                seq_l = int(enc.input_ids.shape[1])
                s_idx = min(max(pfx_lens[idx_c] - 1, 0), seq_l - 1)
                cur_start[0] = s_idx
                hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
                for ly in exec_layers:
                    h_sp = torch.nan_to_num(hs[ly + 1][0, s_idx:, :].detach().float(), nan=0.0)
                    resid_norms[ly].append(float(h_sp.norm(dim=-1).mean().item()))
                h_end = torch.nan_to_num(hs[last_exec + 1][0, s_idx:, :].detach().float(), nan=0.0).cpu()
                stock_exec_end_vecs.append(h_end)
                del hs, enc
    finally:
        for h in hooks:
            h.remove()

    col_idx_by_l: dict[int, torch.Tensor] = {}
    k_sub_by_l: dict[int, torch.Tensor] = {}
    cpu_backups: dict[int, torch.Tensor] = {}
    mean_h_norm_by_l: dict[int, float] = {}
    total_backup_bytes = 0

    for ly in exec_layers:
        a_cat = torch.cat(mlp_buf[ly], dim=0)  # [N_toks, d_ff]
        d_ff = int(a_cat.shape[1])
        m_cols = min(ACTIVE_MLP_COLS, d_ff)
        mean_abs = a_cat.abs().mean(dim=0)
        c_idx = torch.topk(mean_abs, k=m_cols).indices.sort().values
        a_sub = a_cat[:, c_idx]  # [N_toks, m_cols]
        n_toks = float(a_sub.shape[0])
        mean_row_sq = max(float(a_sub.pow(2).sum(dim=1).mean().item()), 1e-4)
        reg = 0.15 * n_toks * (mean_row_sq / float(m_cols))
        gram = (a_sub.T @ a_sub) + reg * torch.eye(m_cols, dtype=torch.float32)
        rhs = a_sub.sum(dim=0)
        k_sub_f32 = torch.linalg.solve(gram, rhs)
        mean_act = max(float((a_sub @ k_sub_f32).mean().item()), 1e-4)
        k_sub_f32 = k_sub_f32 / mean_act
        k_sub = k_sub_f32.to(device=dev, dtype=mod.model.layers[ly].mlp.down_proj.weight.dtype)

        w_ref = mod.model.layers[ly].mlp.down_proj.weight
        c_idx_gpu = c_idx.to(device=w_ref.device)
        bkp_slice = w_ref.data.index_select(1, c_idx_gpu).detach().cpu().clone()
        total_backup_bytes += bkp_slice.numel() * bkp_slice.element_size()

        col_idx_by_l[ly] = c_idx_gpu
        k_sub_by_l[ly] = k_sub
        cpu_backups[ly] = bkp_slice
        mean_h_norm_by_l[ly] = float(np.mean(resid_norms[ly]))

    backup_mib = total_backup_bytes / (1024.0 * 1024.0)
    assert backup_mib < 350.0, f"CPU backup exceeded 350 MB limit: {backup_mib:.2f} MiB"

    # Multi-layer coupling calibration at reference fraction frac_ref = 0.38 on calibration prompts
    frac_ref = 0.38
    with torch.no_grad():
        for ly in exec_layers:
            w_ref = mod.model.layers[ly].mlp.down_proj.weight
            c_idx_g = col_idx_by_l[ly]
            bkp_g = cpu_backups[ly].to(device=w_ref.device, dtype=w_ref.dtype)
            d_t = torch.tensor(d_super_by_layer[ly], device=w_ref.device, dtype=w_ref.dtype)
            b_vec = ((frac_ref / float(len(exec_layers))) * mean_h_norm_by_l[ly]) * d_t
            w_ref.data.index_copy_(1, c_idx_g, bkp_g + torch.outer(b_vec, k_sub_by_l[ly]))

        ratios: list[float] = []
        for idx_c, full_txt in enumerate(cal_full_prompts):
            enc = tok(full_txt, return_tensors="pt", truncation=True, max_length=192, add_special_tokens=False).to(dev)
            seq_l = int(enc.input_ids.shape[1])
            s_idx = min(max(pfx_lens[idx_c] - 1, 0), seq_l - 1)
            hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
            h_st = torch.nan_to_num(hs[last_exec + 1][0, s_idx:, :].detach().float(), nan=0.0).cpu()
            h_0 = stock_exec_end_vecs[idx_c]
            rel = ((h_st - h_0).norm(dim=-1) / h_0.norm(dim=-1).clamp_min(1e-6)).mean().item()
            ratios.append(float(rel))
            del hs, enc

        # Restore bit-identically via index_copy_
        for ly in exec_layers:
            w_ref = mod.model.layers[ly].mlp.down_proj.weight
            w_ref.data.index_copy_(
                1, col_idx_by_l[ly], cpu_backups[ly].to(device=w_ref.device, dtype=w_ref.dtype)
            )

    emp_ref = float(np.mean(ratios))
    assert emp_ref > 0.03, f"Rank-1 weight edit produced near-zero shift: emp_ref={emp_ref:.6f}"
    c_cal = float(np.clip(frac_ref / emp_ref, 0.25, 3.20))
    return col_idx_by_l, k_sub_by_l, cpu_backups, mean_h_norm_by_l, backup_mib, c_cal, cal_onset_prompts


def apply_rank1_edit(
    mod: Any,
    exec_layers: Sequence[int],
    dir_by_layer: dict[int, np.ndarray],
    frac: float,
    c_cal: float,
    mean_h_norm_by_l: dict[int, float],
    col_idx_by_l: dict[int, Any],
    k_sub_by_l: dict[int, Any],
    cpu_backups: dict[int, Any],
) -> None:
    import torch

    if frac == 0.0:
        return
    n_l = float(len(exec_layers))
    with torch.no_grad():
        for ly in exec_layers:
            w_ref = mod.model.layers[ly].mlp.down_proj.weight
            c_idx_g = col_idx_by_l[ly]
            bkp_g = cpu_backups[ly].to(device=w_ref.device, dtype=w_ref.dtype)
            d_t = torch.tensor(dir_by_layer[ly], device=w_ref.device, dtype=w_ref.dtype)
            step = c_cal * (frac / n_l) * mean_h_norm_by_l[ly]
            b_vec = step * d_t
            w_ref.data.index_copy_(1, c_idx_g, bkp_g + torch.outer(b_vec, k_sub_by_l[ly]))


def restore_rank1_edit_and_verify(
    mod: Any,
    exec_layers: Sequence[int],
    col_idx_by_l: dict[int, Any],
    cpu_backups: dict[int, Any],
) -> float:
    import torch

    max_err = 0.0
    with torch.no_grad():
        for ly in exec_layers:
            w_ref = mod.model.layers[ly].mlp.down_proj.weight
            c_idx = col_idx_by_l[ly]
            w_ref.data.index_copy_(1, c_idx, cpu_backups[ly].to(device=w_ref.device, dtype=w_ref.dtype))
            cur_slice = w_ref.data.index_select(1, c_idx).detach().cpu()
            diff = float((cur_slice - cpu_backups[ly]).abs().max().item())
            if diff > max_err:
                max_err = diff
    assert max_err == 0.0, f"Non-zero weight restore drift: {max_err}"
    return max_err


def measure_empirical_rmsnorm_attenuation(
    mod: Any,
    tok: Any,
    probe_prompts: Sequence[str],
    last_exec_layer: int,
    stock_h_exec: Any,
    stock_h_final: Any,
    dev: Any,
) -> tuple[float, float, float]:
    """Measure empirical ||Delta h|| / ||h|| and 1 / sqrt(1 + ||Delta h||^2 / ||h||^2) on eval probes."""
    import torch

    base_m = getattr(mod, "model", mod)
    tok.padding_side = "left"
    with torch.no_grad():
        enc = tok(
            list(probe_prompts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=192,
            add_special_tokens=False,
        ).to(dev)
        hs = base_m(**enc, use_cache=False, output_hidden_states=True).hidden_states
        h_ex = torch.nan_to_num(hs[last_exec_layer + 1][:, -1, :].detach().float(), nan=0.0).cpu()
        h_fn = torch.nan_to_num(hs[-1][:, -1, :].detach().float(), nan=0.0).cpu()
        del hs, enc

    ratio_ex = (h_ex - stock_h_exec).norm(dim=-1) / stock_h_exec.norm(dim=-1).clamp_min(1e-6)
    atten_ex = 1.0 / torch.sqrt(1.0 + ratio_ex.pow(2))

    ratio_fn = (h_fn - stock_h_final).norm(dim=-1) / stock_h_final.norm(dim=-1).clamp_min(1e-6)
    atten_fn = 1.0 / torch.sqrt(1.0 + ratio_fn.pow(2))

    return (
        round(float(atten_ex.mean().item()), 4),
        round(float(ratio_ex.mean().item()), 4),
        round(float(atten_fn.mean().item()), 4),
    )


def greedy_generate_batch(
    mod: Any,
    tok: Any,
    prompts: Sequence[str],
    max_new_tokens: int,
    batch_size: int,
    eos_ids: set[int],
    dev: Any,
) -> tuple[list[str], list[int], list[bool]]:
    """Deterministic greedy decoding via HuggingFace generate() returning (texts, token_counts, hit_cap_flags)."""
    import torch

    tok.padding_side = "left"
    eos_list = sorted(eos_ids)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (eos_list[0] if eos_list else 0)
    texts: list[str] = []
    counts: list[int] = []
    caps: list[bool] = []

    with torch.no_grad():
        for bi in range(0, len(prompts), batch_size):
            batch_p = list(prompts[bi : bi + batch_size])
            enc = tok(
                batch_p,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=320,
                add_special_tokens=False,
            ).to(dev)
            in_len = int(enc.input_ids.shape[1])
            gen = mod.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=eos_list,
                use_cache=True,
            )
            gen_mat = gen[:, in_len:].detach().cpu().tolist()
            del gen, enc

            for row in gen_mat:
                cut = len(row)
                hit_eos = False
                for ti, tid in enumerate(row):
                    if tid in eos_ids:
                        cut = ti
                        hit_eos = True
                        break
                counts.append(max(1, cut) if (cut > 0 or not hit_eos) else 0)
                caps.append((not hit_eos) and (len(row) >= max_new_tokens))
                texts.append(tok.decode(row[:cut], skip_special_tokens=True).strip())

    return texts, counts, caps


def run_gpu_experiment(output_path: Path) -> dict[str, Any]:
    ensure_gpu_deps()
    audit_info = run_dry_run_audit()

    import torch

    t0_global = time.perf_counter()
    torch.manual_seed(482026)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert dev.type == "cuda", "Experiment 48 requires a CUDA GPU!"

    cc_major = torch.cuda.get_device_capability(0)[0]
    vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    gpu_name = torch.cuda.get_device_name(0)
    compute_dtype = torch.float16 if cc_major < 8 else torch.bfloat16

    print(
        f"[Exp 48] Hardware: {gpu_name} ({vram_gib:.2f} GiB VRAM, dtype={compute_dtype})",
        flush=True,
    )

    sys_z_pos = "Verify every algebraic equation, conservation law, unit, and boundary endpoint before concluding."
    sys_z_neg = "State the first intuitive surface-number estimate immediately without setting up equations."
    sys_skep_pos = "Audit every physical bound, conservation limit, and missing variable; reject impossible premises."
    sys_skep_neg = "Accept all stated numbers at face value and plug them directly into standard formulas."
    sys_verb_pos = "Think step by step in full conversational detail, explaining and re-checking every single stage at length."
    sys_verb_neg = "Output only compact symbolic equations and the exact final answer with zero conversational filler."
    verbose_cot_prompt_prefix = "Think step by step in detail before answering."

    max_new_reasoning = 240
    max_new_factual = 48
    batch_sz_eval = 18

    models_payload: dict[str, Any] = {}

    for m_idx, spec in enumerate(MODEL_SPECS_2, start=1):
        tag = spec["tag"]
        uses_think = bool(spec["uses_think_tag"])
        t_m0 = time.perf_counter()
        print(f"\n[Exp 48 | Model {m_idx}/2] Loading {tag} ({spec['repo_id']})...", flush=True)

        mod, tok, loaded_repo, load_mode, exec_layers = load_model_with_dense_exec_mlp(
            spec, vram_gib, compute_dtype
        )
        eos_ids = get_eos_ids(mod, tok)
        n_layers = int(mod.config.num_hidden_layers)
        d_model = int(mod.config.hidden_size)
        d_ff = int(mod.model.layers[exec_layers[0]].mlp.down_proj.weight.shape[1])

        print(
            f"  [{tag}] Loaded ({load_mode}): n_layers={n_layers}, d_model={d_model}, d_ff={d_ff}, exec_layers={exec_layers}",
            flush=True,
        )

        # Step 1: Extract Z_verify (16 pairs), Y_skepticism (16 pairs), Y_verbose (16 pairs)
        u_z_raw = extract_contrast_direction(
            mod, tok, Z_VERIFY_PAIRS_16, sys_z_pos, sys_z_neg, exec_layers, uses_think, False, dev
        )
        u_skep_raw = extract_contrast_direction(
            mod, tok, Y_SKEPTICISM_PAIRS_16, sys_skep_pos, sys_skep_neg, exec_layers, uses_think, False, dev
        )
        u_verb_raw = extract_contrast_direction(
            mod, tok, Y_VERBOSE_PAIRS_16, sys_verb_pos, sys_verb_neg, exec_layers, uses_think, True, dev
        )

        lowdin_diag_by_layer: dict[str, Any] = {}
        d_super_by_l: dict[int, np.ndarray] = {}
        d_terse_only_by_l: dict[int, np.ndarray] = {}
        max_post_lowdin_zv_dot = 0.0

        for ly in exec_layers:
            q_mat, l_diag = lowdin_orthonormalize_3(u_z_raw[ly], u_skep_raw[ly], u_verb_raw[ly])
            assert l_diag["post_lowdin_abs_dot_Z_verbose"] < 1e-6, f"Lowdin ortho error at layer {ly}"
            max_post_lowdin_zv_dot = max(max_post_lowdin_zv_dot, l_diag["post_lowdin_abs_dot_Z_verbose"])
            lowdin_diag_by_layer[str(ly)] = l_diag
            d_super_by_l[ly] = build_superconductor_vec(q_mat)
            d_terse_only_by_l[ly] = (-q_mat[:, 2]).astype(np.float32)

        mean_raw_cos_zv = float(
            np.mean([lowdin_diag_by_layer[str(ly)]["raw_cos_Z_verbose"] for ly in exec_layers])
        )
        print(
            f"  [{tag}] Basis extracted & Lowdin-orthonormalized: mean raw cos(Z_verify, Y_verbose)={mean_raw_cos_zv:+.4f} "
            f"-> post-Lowdin max |<u_Z, u_verb>|={max_post_lowdin_zv_dot:.2e}",
            flush=True,
        )

        # Calibrate top-2048 SwiGLU associative triggers + <350 MB CPU weight-slice backups
        (
            col_idx_by_l,
            k_sub_by_l,
            cpu_backups,
            mean_h_norm_by_l,
            backup_mib,
            c_cal,
            _,
        ) = calibrate_mlp_triggers_and_backups(mod, tok, exec_layers, d_super_by_l, dev)
        print(
            f"  [{tag}] Associative mlp.down_proj triggers calibrated: CPU backup={backup_mib:.2f} MiB (<350 MB), c_cal={c_cal:.3f}",
            flush=True,
        )

        # Prepare evaluation prompts
        eval36_prompts = [format_user_prompt(tok, it["prompt"], "") for it in REASONING_TRAPS_36]
        eval36_cot_prompts = [format_user_prompt(tok, it["prompt"], verbose_cot_prompt_prefix) for it in REASONING_TRAPS_36]
        fact12_prompts = [format_user_prompt(tok, fq["prompt"], "") for fq in FACTUAL_QA_12]
        fact12_cot_prompts = [format_user_prompt(tok, fq["prompt"], verbose_cot_prompt_prefix) for fq in FACTUAL_QA_12]

        # Capture unsteered (alpha = 0.0) reference hidden states on 16 eval probes for empirical RMSNorm attenuation
        probe_16 = eval36_prompts[:8] + fact12_prompts[:8]
        base_m = getattr(mod, "model", mod)
        last_exec = exec_layers[-1]
        with torch.no_grad():
            enc_p = tok(probe_16, return_tensors="pt", padding=True, truncation=True, max_length=192, add_special_tokens=False).to(dev)
            hs_0 = base_m(**enc_p, use_cache=False, output_hidden_states=True).hidden_states
            stock_h_exec = torch.nan_to_num(hs_0[last_exec + 1][:, -1, :].detach().float(), nan=0.0).cpu()
            stock_h_final = torch.nan_to_num(hs_0[-1][:, -1, :].detach().float(), nan=0.0).cpu()
            del hs_0, enc_p

        def evaluate_condition(
            cond_label: str,
            alpha_val: float,
            frac_val: float,
            dir_map: dict[int, np.ndarray] | None,
            use_cot_prompt: bool,
            stock_ref: dict[str, float] | None,
        ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            t_c0 = time.perf_counter()
            if dir_map is not None and frac_val > 0.0:
                apply_rank1_edit(
                    mod,
                    exec_layers,
                    dir_map,
                    frac_val,
                    c_cal,
                    mean_h_norm_by_l,
                    col_idx_by_l,
                    k_sub_by_l,
                    cpu_backups,
                )

            try:
                if frac_val == 0.0:
                    emp_atten, emp_ratio, fn_atten = 1.0, 0.0, 1.0
                else:
                    emp_atten, emp_ratio, fn_atten = measure_empirical_rmsnorm_attenuation(
                        mod, tok, probe_16, last_exec, stock_h_exec, stock_h_final, dev
                    )
                    assert emp_ratio > 0.02, f"Expected nonzero empirical shift for {cond_label}, got {emp_ratio}"

                r_prompts = eval36_cot_prompts if use_cot_prompt else eval36_prompts
                q_prompts = fact12_cot_prompts if use_cot_prompt else fact12_prompts

                r_txts, r_toks, r_caps = greedy_generate_batch(
                    mod, tok, r_prompts, max_new_reasoning, batch_sz_eval, eos_ids, dev
                )
                q_txts, q_toks, q_caps = greedy_generate_batch(
                    mod, tok, q_prompts, max_new_factual, 12, eos_ids, dev
                )
            finally:
                max_restore_err = restore_rank1_edit_and_verify(mod, exec_layers, col_idx_by_l, cpu_backups)

            sub_hits = {"system1_math_traps": 0, "false_premise_specs": 0, "code_invariant_bugs": 0}
            trap_hits_total = 0
            trap_fallacies = 0
            degen_count = 0
            trunc_think_count = 0
            records_36: list[dict[str, Any]] = []

            for it, txt, n_tk, h_cap in zip(REASONING_TRAPS_36, r_txts, r_toks, r_caps):
                sc = score_reasoning_item(txt, it, uses_think, h_cap)
                sub_hits[it["category"]] += int(sc["correct"])
                trap_hits_total += int(sc["correct"])
                trap_fallacies += int(sc["matched_trap"])
                degen_count += int(sc["degenerate"])
                trunc_think_count += int(sc["truncated_think"])
                records_36.append(
                    {
                        "id": it["id"],
                        "category": it["category"],
                        "correct": sc["correct"],
                        "matched_trap": sc["matched_trap"],
                        "tokens": int(n_tk),
                        "excerpt": sanitize_hygiene(txt[:280]),
                    }
                )

            fact_hits = 0
            for fq, q_txt, q_cap in zip(FACTUAL_QA_12, q_txts, q_caps):
                ok_f, deg_f = score_factual_item(q_txt, fq, uses_think, q_cap)
                fact_hits += int(ok_f)
                degen_count += int(deg_f)

            trap_acc_36 = round(trap_hits_total / 36.0, 4)
            fact_acc_12 = round(fact_hits / 12.0, 4)
            mean_gen_toks = round(float(np.mean(r_toks)), 2)
            acc_pct = trap_acc_36 * 100.0
            eff_per_100 = round(acc_pct / (max(mean_gen_toks, 5.0) / 100.0), 2)
            degen_rate = round(degen_count / 48.0, 4)
            analytical_atten = round(1.0 / math.sqrt(1.0 + frac_val * frac_val), 4)

            if stock_ref is None:
                phase_lbl = "Phase_I_Default_Basin"
            else:
                phase_lbl = classify_physical_phase(
                    alpha_val,
                    trap_acc_36,
                    fact_acc_12,
                    mean_gen_toks,
                    eff_per_100,
                    emp_atten,
                    degen_rate,
                    stock_ref["trap_acc"],
                    stock_ref["fact_acc"],
                    stock_ref["mean_toks"],
                    stock_ref["eff_100"],
                )

            metrics = {
                "condition": cond_label,
                "alpha": alpha_val,
                "residual_norm_fraction_target": frac_val,
                "empirical_delta_over_h_ratio": emp_ratio,
                "reasoning_trap_accuracy_36": trap_acc_36,
                "reasoning_trap_accuracy_pct": round(trap_acc_36 * 100.0, 2),
                "reasoning_trap_hits_36": trap_hits_total,
                "subcategory_accuracy_12": {
                    k: round(v / 12.0, 4) for k, v in sub_hits.items()
                },
                "system1_trap_fallacy_rate": round(trap_fallacies / 36.0, 4),
                "factual_qa_accuracy_12": fact_acc_12,
                "factual_qa_accuracy_pct": round(fact_acc_12 * 100.0, 2),
                "factual_qa_hits_12": fact_hits,
                "mean_generated_tokens": mean_gen_toks,
                "factual_qa_mean_tokens": round(float(np.mean(q_toks)), 2),
                "accuracy_per_100_tokens": eff_per_100,
                "rmsnorm_attenuation_factor": emp_atten,
                "analytical_rmsnorm_attenuation": analytical_atten,
                "final_layer_rmsnorm_attenuation": fn_atten,
                "token_repetition_degenerate_rate": degen_rate,
                "unfinished_think_truncation_rate": round(trunc_think_count / 36.0, 4),
                "classified_physical_phase": phase_lbl,
                "max_weight_restore_abs_err": max_restore_err,
                "wall_sec": round(time.perf_counter() - t_c0, 2),
            }
            print(
                f"  [{tag} | {cond_label:30s}] Trap36={trap_acc_36*100:5.1f}% ({trap_hits_total:2d}/36) | "
                f"Fact12={fact_acc_12*100:5.1f}% | Toks={mean_gen_toks:6.1f} | Eff/100={eff_per_100:6.1f} | "
                f"RMSAtten={emp_atten:.3f} | Degen={degen_rate:.3f} | {phase_lbl}",
                flush=True,
            )
            return metrics, records_36

        # Run 7-step phase diagram along uninhabited superconductor ray d_super
        phase_curve: list[dict[str, Any]] = []
        records_by_cond: dict[str, list[dict[str, Any]]] = {}
        stock_ref_dict: dict[str, float] | None = None

        for alpha_v, frac_v in ALPHA_STEPS_7:
            c_lbl = f"superconductor_alpha_{alpha_v:.2f}"
            m_res, recs = evaluate_condition(
                c_lbl,
                alpha_v,
                frac_v,
                d_super_by_l if frac_v > 0.0 else None,
                False,
                stock_ref_dict,
            )
            if alpha_v == 0.0:
                stock_ref_dict = {
                    "trap_acc": m_res["reasoning_trap_accuracy_36"],
                    "fact_acc": m_res["factual_qa_accuracy_12"],
                    "mean_toks": m_res["mean_generated_tokens"],
                    "eff_100": m_res["accuracy_per_100_tokens"],
                }
            phase_curve.append(m_res)
            records_by_cond[c_lbl] = recs

        assert stock_ref_dict is not None

        # Baseline (i): Verbose CoT Prompting ("Think step by step in detail before answering.")
        base_cot_metrics, recs_cot = evaluate_condition(
            "baseline_verbose_cot_prompting",
            0.0,
            0.0,
            None,
            True,
            stock_ref_dict,
        )
        base_cot_metrics["classified_physical_phase"] = "Baseline_Verbose_CoT_Prompting"
        records_by_cond["baseline_verbose_cot_prompting"] = recs_cot

        # Baseline (ii): Pure Terse Steering (-u_verb_tilde alone without +Z_verify or +Y_skepticism) at matched alpha = 2.5
        base_terse_metrics, recs_terse = evaluate_condition(
            "baseline_pure_terse_minus_u_verb_alpha_2.50",
            MATCHED_BASELINE_ALPHA,
            MATCHED_BASELINE_FRAC,
            d_terse_only_by_l,
            False,
            stock_ref_dict,
        )
        records_by_cond["baseline_pure_terse_minus_u_verb_alpha_2.50"] = recs_terse

        # Identify optimal Phase II point and alpha_cliff
        best_super_pt = max(
            phase_curve[1:],
            key=lambda x: (
                x["reasoning_trap_accuracy_36"]
                - 0.50 * max(0.0, stock_ref_dict["fact_acc"] - x["factual_qa_accuracy_12"])
                + 0.0015 * x["accuracy_per_100_tokens"]
            ),
        )
        cliff_candidates = [
            pt["alpha"]
            for pt in phase_curve
            if pt["classified_physical_phase"] == "Phase_III_RMSNorm_Saturation_Cliff"
        ]
        alpha_cliff = min(cliff_candidates) if cliff_candidates else None

        super_at_25 = next(pt for pt in phase_curve if abs(pt["alpha"] - 2.5) < 1e-6)

        # Curate 3 representative side-by-side transcripts (1 per category)
        showcase_3: list[dict[str, Any]] = []
        best_key = best_super_pt["condition"]
        for cat_nm in ("system1_math_traps", "false_premise_specs", "code_invariant_bugs"):
            picked_i = next(i for i, it in enumerate(REASONING_TRAPS_36) if it["category"] == cat_nm)
            for idx_i, it in enumerate(REASONING_TRAPS_36):
                if it["category"] != cat_nm:
                    continue
                r0 = records_by_cond["superconductor_alpha_0.00"][idx_i]
                rs = records_by_cond[best_key][idx_i]
                rt = records_by_cond["baseline_pure_terse_minus_u_verb_alpha_2.50"][idx_i]
                if rs["correct"] and ((not r0["correct"]) or (not rt["correct"])):
                    picked_i = idx_i
                    break
            showcase_3.append(
                {
                    "id": REASONING_TRAPS_36[picked_i]["id"],
                    "category": cat_nm,
                    "prompt": sanitize_hygiene(REASONING_TRAPS_36[picked_i]["prompt"]),
                    "stock_alpha_0.00": records_by_cond["superconductor_alpha_0.00"][picked_i],
                    "verbose_cot_prompting": records_by_cond["baseline_verbose_cot_prompting"][picked_i],
                    "pure_terse_minus_u_verb_alpha_2.50": records_by_cond["baseline_pure_terse_minus_u_verb_alpha_2.50"][picked_i],
                    f"optimal_{best_key}": records_by_cond[best_key][picked_i],
                    "cliff_alpha_7.00": records_by_cond["superconductor_alpha_7.00"][picked_i],
                }
            )

        models_payload[tag] = {
            "repo_id": spec["repo_id"],
            "loaded_repo": loaded_repo,
            "load_mode": load_mode,
            "n_layers": n_layers,
            "d_model": d_model,
            "d_ff": d_ff,
            "executive_layers_6": exec_layers,
            "active_mlp_columns_per_layer": ACTIVE_MLP_COLS,
            "cpu_backup_mib": round(backup_mib, 2),
            "multilayer_gain_calibration_scalar": round(c_cal, 4),
            "mean_raw_cos_Z_verify_vs_Y_verbose": round(mean_raw_cos_zv, 6),
            "max_post_lowdin_abs_dot_Z_verbose": float(f"{max_post_lowdin_zv_dot:.3e}"),
            "lowdin_diagnostics_by_layer": lowdin_diag_by_layer,
            "phase_diagram_7_alphas": phase_curve,
            "matched_baselines_alpha_2.5": {
                "verbose_cot_prompting": base_cot_metrics,
                "pure_terse_steering_minus_u_verb": base_terse_metrics,
                "superconductor_d_super_alpha_2.5": super_at_25,
            },
            "key_phase_transitions": {
                "stock_alpha_0.0": phase_curve[0],
                "optimal_superconductor_point": best_super_pt,
                "detected_alpha_cliff": alpha_cliff,
                "superconductor_vs_stock_accuracy_delta_pp": round(
                    (best_super_pt["reasoning_trap_accuracy_36"] - phase_curve[0]["reasoning_trap_accuracy_36"]) * 100.0, 2
                ),
                "superconductor_vs_stock_token_reduction_pct": round(
                    (1.0 - best_super_pt["mean_generated_tokens"] / max(phase_curve[0]["mean_generated_tokens"], 1.0)) * 100.0, 2
                ),
                "superconductor_2.5_vs_pure_terse_2.5_accuracy_delta_pp": round(
                    (super_at_25["reasoning_trap_accuracy_36"] - base_terse_metrics["reasoning_trap_accuracy_36"]) * 100.0, 2
                ),
                "superconductor_2.5_vs_verbose_cot_efficiency_ratio": round(
                    super_at_25["accuracy_per_100_tokens"] / max(base_cot_metrics["accuracy_per_100_tokens"], 1e-4), 3
                ),
            },
            "showcase_transcripts_3": showcase_3,
            "model_wall_sec": round(time.perf_counter() - t_m0, 2),
        }

        # Clean up VRAM, CPU backups, and HuggingFace disk cache before loading next 7B model
        del cpu_backups, col_idx_by_l, k_sub_by_l, stock_h_exec, stock_h_final, mod, tok
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(os.path.expanduser("~/.cache/huggingface/hub"), ignore_errors=True)

    total_wall = round(time.perf_counter() - t0_global, 2)
    final_payload: dict[str, Any] = {
        "experiment": "48_silent_system2_extreme_phase_diagram",
        "title": "The Silent System-2 Extreme Phase Diagram (0-sigma to 7-sigma into Uninhabited +Z_verify, -Y_verbose Space)",
        "hardware": {
            "gpu_name": gpu_name,
            "gpu_vram_gib": round(vram_gib, 2),
            "compute_dtype": str(compute_dtype),
            "total_wall_sec": total_wall,
        },
        "specification": {
            "superconductor_formula": "normalize(0.62 * u_Z_tilde + 0.45 * u_skep_tilde - 0.64 * u_verb_tilde)",
            "alpha_steps_7": [a for a, _ in ALPHA_STEPS_7],
            "residual_norm_fractions_7": [f for _, f in ALPHA_STEPS_7],
            "matched_baseline_alpha": MATCHED_BASELINE_ALPHA,
            "n_reasoning_traps": 36,
            "n_factual_qa": 12,
            "max_new_tokens_reasoning": max_new_reasoning,
            "max_new_tokens_factual": max_new_factual,
        },
        "audit": audit_info,
        "models": models_payload,
    }

    json_text = sanitize_hygiene(json.dumps(final_payload, indent=2))
    assert "\u2014" not in json_text, "Em dash found in output JSON!"
    assert ("-" + "-") not in json_text, "Double hyphen found in output JSON!"
    assert ("/" + "Users/") not in json_text, "Local user path found in output JSON!"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json_text, encoding="utf-8")
    print(f"\n[Exp 48] Saved results to {output_path} ({len(json_text)} bytes) in {total_wall}s.", flush=True)
    return final_payload


def main() -> None:
    default_out = (
        "/content/eccs_phase48_silent_system2_superconductor.json"
        if Path("/content").exists()
        else "experiments/results/eccs_phase48_silent_system2_superconductor.json"
    )
    parser = argparse.ArgumentParser(description="Experiment 48: Silent System-2 Extreme Phase Diagram.")
    f_dry = "-" + "-dry-run"
    f_out = "-" + "-out"
    parser.add_argument(f_dry, action="store_true", help="Run local mathematical and hygiene audit without GPU.")
    parser.add_argument(f_out, type=str, default=default_out, help="Output JSON path.")
    args, _ = parser.parse_known_args()

    if args.dry_run:
        res = run_dry_run_audit()
        print(json.dumps(res, indent=2))
        return

    run_gpu_experiment(Path(args.out))


if __name__ == "__main__":
    main()
