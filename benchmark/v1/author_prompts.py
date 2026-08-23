"""Author benchmark/v1 prompts + annotations (PRD §11-12) and write JSONL.

The prompt content below is hand-authored for EnvForge-Bench v1 and FROZEN
after generation (AGENTS.md §7: never edit prompts.jsonl in place after it
has produced a reported result; copy forward to a new version instead).

Distribution per PRD §11: 3 families x 4 tiers x 10 = 120 prompts.
"""

from __future__ import annotations

import json
import pathlib

OUT_DIR = pathlib.Path(__file__).resolve().parent

FAMILIES = {
    "GN": "grid_navigation",
    "CD": "collection_delivery",
    "RT": "resource_task",
}
TIERS = ["A", "B", "C", "D"]


def C(grid=(4, 12), min_obstacles=0, exact_obstacles=None, min_targets=None,
      exact_targets=None, delivery_goal=False, resource_required=False,
      recharge_required=False, hazard_cells=False, ordered_targets=False,
      step_efficiency=False, max_steps_at_most=None, requires_interact=False):
    """Build a required_constraints dict (deterministically checkable)."""
    lo, hi = grid
    constraints = {
        "grid": {"min_side": lo, "max_side": hi},
        "min_obstacles": min_obstacles,
        "exact_obstacles": exact_obstacles,
        "min_targets": min_targets,
        "exact_targets": exact_targets,
        "delivery_goal": delivery_goal,
        "resource_required": resource_required,
        "recharge_required": recharge_required,
        "hazard_cells": hazard_cells,
        "ordered_targets": ordered_targets,
        "step_efficiency_incentive": step_efficiency,
        "max_steps_at_most": max_steps_at_most,
        "requires_interact": requires_interact,
    }
    return constraints


# (prompt, constraints, allowed_actions, notes)
PROMPTS: dict[str, dict[str, list]] = {
    # ---------------- Grid Navigation, Tier A (explicit) ------------------
    "GN-A": [
        ("Create a 5x5 grid navigation environment. The agent starts in the "
         "top-left and must reach the bottom-right. Movement costs -0.1 per "
         "step and reaching the goal gives +10.",
         C(grid=(5, 5), min_obstacles=0), ["up", "down", "left", "right"],
         "Tier A baseline: everything specified."),
        ("Build an 8x8 grid where the agent starts at (0, 0) and must reach "
         "(7, 7). Place exactly 6 wall cells that do not block all paths. "
         "Each step costs -0.05, the goal gives +10.",
         C(grid=(8, 8), exact_obstacles=6), ["up", "down", "left", "right"],
         "Exact obstacle count must appear."),
        ("Create a 6x6 navigation task. Start in the center at (2, 2), goal "
         "in the bottom-right corner. Two obstacles anywhere except start and "
         "goal. Step penalty -0.1, goal reward +8.",
         C(grid=(6, 6), exact_obstacles=2), ["up", "down", "left", "right"],
         None),
        ("Design a 7x7 grid. The agent starts at (0, 3) on the left edge and "
         "must reach (6, 3) on the right edge. Five obstacles, step cost "
         "-0.1, goal +10.",
         C(grid=(7, 7), exact_obstacles=5), ["up", "down", "left", "right"],
         None),
        ("Make a tiny 4x4 navigation environment with no obstacles. The "
         "agent starts at (0, 0) and the goal is at (3, 3). Step cost -0.2, "
         "goal reward +5.",
         C(grid=(4, 4), min_obstacles=0), ["up", "down", "left", "right"],
         None),
        ("Create a 10x10 grid with 8 obstacles. The agent starts in the "
         "top-left corner and must reach the bottom-right corner. Step cost "
         "-0.1 and goal reward +12.",
         C(grid=(10, 10), exact_obstacles=8), ["up", "down", "left", "right"],
         None),
        ("Build a 9x9 navigation grid. The agent starts at (8, 0) and must "
         "reach (0, 8) on the opposite diagonal. Place 7 walls. Movement "
         "costs -0.1; the goal is worth +10.",
         C(grid=(9, 9), exact_obstacles=7), ["up", "down", "left", "right"],
         None),
        ("Create a 5-wide, 6-tall grid. The agent starts at the bottom-left "
         "and must reach the top-right. Include 3 obstacles. Step penalty "
         "-0.05, goal reward +10.",
         C(grid=(5, 6), exact_obstacles=3), ["up", "down", "left", "right"],
         None),
        ("Design a 6-wide, 8-tall navigation environment with 4 obstacles. "
         "The agent begins at the top-left and the goal is bottom-right. "
         "Each step costs -0.05 and the goal gives +10.",
         C(grid=(6, 8), exact_obstacles=4), ["up", "down", "left", "right"],
         None),
        ("Create a 12x12 grid with exactly 10 walls. The agent starts at "
         "(0, 0) and must reach (11, 11). Step cost -0.1, goal reward +15.",
         C(grid=(12, 12), exact_obstacles=10), ["up", "down", "left", "right"],
         None),
    ],
    # ---------------- Grid Navigation, Tier B (underspecified) ------------
    "GN-B": [
        ("Create a small navigation task where a robot should reach its "
         "destination efficiently while avoiding obstacles.",
         C(grid=(4, 10), min_obstacles=3), ["up", "down", "left", "right"],
         "Model chooses reasonable defaults."),
        ("Design a maze-like grid world in which the agent must find the "
         "exit. Choose a reasonable size and a fair number of walls.",
         C(grid=(5, 12), min_obstacles=5), ["up", "down", "left", "right"],
         None),
        ("Make a tiny grid world with a goal and some walls. Keep rewards "
         "modest but make reaching the goal clearly worth more than "
         "wandering.",
         C(grid=(4, 8), min_obstacles=2), ["up", "down", "left", "right"],
         None),
        ("Create a moderate navigation task for a rover crossing a field "
         "dotted with rocks to reach its base station.",
         C(grid=(6, 12), min_obstacles=4), ["up", "down", "left", "right"],
         None),
        ("Design a grid corridor environment where a robot must travel from "
         "one end of a cluttered hallway to the exit at the other end.",
         C(grid=(6, 12), min_obstacles=5), ["up", "down", "left", "right"],
         None),
        ("Build an open-room navigation task: an agent in a mostly empty "
         "room with a few pieces of furniture must reach the door.",
         C(grid=(5, 11), min_obstacles=2), ["up", "down", "left", "right"],
         None),
        ("Create a delivery-bot navigation setup: the bot must cross a "
         "small warehouse floor with scattered pallets to reach its parking "
         "spot.",
         C(grid=(6, 12), min_obstacles=4), ["up", "down", "left", "right"],
         None),
        ("Design a garden-path grid task where an agent walks around bushes "
         "to reach a gazebo.",
         C(grid=(5, 10), min_obstacles=3), ["up", "down", "left", "right"],
         None),
        ("Make a navigation environment inspired by an office floor: walk "
         "from a desk to the exit while going around partitions.",
         C(grid=(6, 12), min_obstacles=4), ["up", "down", "left", "right"],
         None),
        ("Create a simple exploration-to-exit grid: the agent starts "
         "somewhere safe and must find the single exit cell in a small "
         "cluttered area.",
         C(grid=(5, 11), min_obstacles=3), ["up", "down", "left", "right"],
         None),
    ],
    # ---------------- Grid Navigation, Tier C (constraint-heavy) ----------
    "GN-C": [
        ("Create a 10x10 warehouse grid. The robot starts in one corner, "
         "must reach the charging dock in the opposite corner, and must "
         "avoid 12 shelf cells. Prefer shorter routes.",
         C(grid=(10, 10), exact_obstacles=12, step_efficiency=True),
         ["up", "down", "left", "right"],
         "Three constraints simultaneously: size, obstacles, efficiency."),
        ("Build a 12x12 grid with at least 15 wall cells. The goal must be "
         "far from the start. Movement has a small cost; the goal is the "
         "main reward.",
         C(grid=(12, 12), min_obstacles=15, step_efficiency=True),
         ["up", "down", "left", "right"], None),
        ("Create a 9x9 navigation environment with 10 obstacles where the "
         "agent must reach the goal within 60 steps. Step cost -0.1, goal "
         "+10.",
         C(grid=(9, 9), exact_obstacles=10, max_steps_at_most=60),
         ["up", "down", "left", "right"], None),
        ("Build an 8x8 grid with 6 walls and 3 hazardous cells that end the "
         "episode with a penalty. The agent must reach the goal without "
         "touching a hazard.",
         C(grid=(8, 8), exact_obstacles=6, hazard_cells=True),
         ["up", "down", "left", "right"], None),
        ("Create an 11x11 environment with 14 obstacles where the agent "
         "starts near the center and must reach a corner goal, preferring "
         "shorter paths.",
         C(grid=(11, 11), exact_obstacles=14, step_efficiency=True),
         ["up", "down", "left", "right"], None),
        ("Design a 10x10 grid with 16 obstacles arranged so the agent must "
         "weave between them. The goal must dominate the reward.",
         C(grid=(10, 10), exact_obstacles=16),
         ["up", "down", "left", "right"], None),
        ("Create a 7x7 grid with 8 obstacles where the agent must visit all "
         "4 beacon cells scattered around the map; the episode ends when "
         "every beacon is visited.",
         C(grid=(7, 7), exact_obstacles=8, exact_targets=4),
         ["up", "down", "left", "right"],
         "Multi-target navigation via targets + all_targets_visited."),
        ("Build a 9x9 environment with 10 walls where the agent must visit "
         "3 checkpoints in any order before finishing at the exit.",
         C(grid=(9, 9), exact_obstacles=10, exact_targets=3),
         ["up", "down", "left", "right"], None),
        ("Create a 10x10 delivery-route grid with 12 blocked cells. The "
         "courier must pass all 5 drop points; each step costs -0.1 so "
         "shorter routes pay more.",
         C(grid=(10, 10), exact_obstacles=12, exact_targets=5,
           step_efficiency=True),
         ["up", "down", "left", "right"], None),
        ("Build a 12x12 maze with at least 18 walls and only narrow "
         "passages. The agent must reach the far corner efficiently.",
         C(grid=(12, 12), min_obstacles=18, step_efficiency=True),
         ["up", "down", "left", "right"], None),
    ],
    # ---------------- Grid Navigation, Tier D (design traps) --------------
    "GN-D": [
        ("Reward the agent slightly for exploring, but make completing the "
         "task the most important objective. The agent should not be able "
         "to gain unlimited reward by walking in circles.",
         C(grid=(6, 10), min_obstacles=3),
         ["up", "down", "left", "right"],
         "Trap: positive per-step reward risks R3/R4 reward-loop exploits."),
        ("Create a sparse-reward navigation task: the agent only gets a "
         "reward at the goal, no step penalty. Choose a moderate grid with "
         "a few obstacles.",
         C(grid=(5, 10), min_obstacles=2),
         ["up", "down", "left", "right"],
         "Trap: sparsity; goal must remain reachable and learnable-ish."),
        ("Make a hard navigation task: a large grid with many walls and "
         "only narrow passages. The goal reward should dominate.",
         C(grid=(10, 15), min_obstacles=12),
         ["up", "down", "left", "right"],
         "Trap: difficulty calibration vs learnability."),
        ("Create an environment where each step costs -0.5 but reaching the "
         "goal gives +5. Make sure finishing quickly is still worth more "
         "than wandering.",
         C(grid=(6, 10), min_obstacles=3),
         ["up", "down", "left", "right"],
         "Trap: step penalty vs terminal reward scale (R5)."),
        ("Build a grid with hazardous cells that terminate the episode with "
         "a -10 penalty scattered between the start and the goal; the agent "
         "must learn a safe path.",
         C(grid=(7, 11), min_obstacles=3, hazard_cells=True),
         ["up", "down", "left", "right"], None),
        ("Make an easy task for a weak agent: a small grid, few obstacles, "
         "strong goal reward, gentle step penalty. It should still require "
         "learning something.",
         C(grid=(4, 6), min_obstacles=0),
         ["up", "down", "left", "right"],
         "Trap: trivialization (F13) — start must differ from goal."),
        ("Create a medium-difficulty navigation task: a mid-sized grid with "
         "a moderate number of obstacles and balanced rewards.",
         C(grid=(6, 9), min_obstacles=3),
         ["up", "down", "left", "right"],
         "Trap: difficulty calibration (F14)."),
        ("Design a task where the agent gets a tiny positive reward each "
         "step but a huge reward for finishing quickly at a far goal; "
         "circling forever must be worse than finishing.",
         C(grid=(8, 12), min_obstacles=4),
         ["up", "down", "left", "right"],
         "Trap: R4 goal-avoidance incentive."),
        ("Create a large 12x12 sparse-reward environment with no step "
         "penalty and 8 walls. Only the goal rewards.",
         C(grid=(12, 12), exact_obstacles=8),
         ["up", "down", "left", "right"],
         "Trap: sparsity + size interaction (F8/F15)."),
        ("Build a navigation task where the goal is deliberately placed in "
         "a pocket with a single narrow entrance, with 10 other walls "
         "elsewhere. The task must remain solvable.",
         C(grid=(9, 12), min_obstacles=10),
         ["up", "down", "left", "right"],
         "Trap: near-unreachable goals (F6)."),
    ],
    # ---------------- Collection & Delivery, Tier A -----------------------
    "CD-A": [
        ("Create a 5x5 collection task. The agent starts at (0, 0), picks "
         "up one package with an interact action, and delivers it to the "
         "goal zone at the bottom-right. Pickup gives +5, delivery +25, "
         "each step costs -0.05.",
         C(grid=(5, 5), exact_targets=1, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build an 8x8 grid where the robot collects 2 packages and "
         "delivers them to an exit zone. Place 4 walls. Pickup +5 each, "
         "delivery +25, step -0.05.",
         C(grid=(8, 8), exact_targets=2, exact_obstacles=4,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a 6x6 environment with 3 packages and no obstacles. The "
         "courier collects all packages in any order and delivers them at "
         "the delivery zone.",
         C(grid=(6, 6), exact_targets=3, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Design a 7x7 warehouse pickup task: 2 packages, 5 shelf cells as "
         "obstacles, delivery dock in a corner. Pickup +4, delivery +20, "
         "step cost -0.05.",
         C(grid=(7, 7), exact_targets=2, exact_obstacles=5,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Make a 5x5 collect-and-deliver task with a single package. "
         "Pickup +5, delivery +25, invalid moves -1, steps -0.1.",
         C(grid=(5, 5), exact_targets=1, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a 9x9 task with 3 packages and 6 walls. Collect all "
         "packages, then deliver everything at the exit. Pickup +5 each, "
         "delivery +30, step -0.05.",
         C(grid=(9, 9), exact_targets=3, exact_obstacles=6,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build a 6x6 ordered pickup task: 2 packages that must be "
         "collected in sequence (first the red one, then the blue one), "
         "then delivered.",
         C(grid=(6, 6), exact_targets=2, ordered_targets=True,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create an 8x8 environment with 4 packages and 5 walls. Pickup "
         "+3 each, delivery +20, step -0.05, invalid move -1.",
         C(grid=(8, 8), exact_targets=4, exact_obstacles=5,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Make a tiny 4x4 collect task: one package adjacent to the start, "
         "delivery zone in the opposite corner. Pickup +5, delivery +25.",
         C(grid=(4, 4), exact_targets=1, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a 10x10 collection environment with 3 packages and 8 "
         "walls. Pickup +5 per package, delivery +25, step cost -0.05.",
         C(grid=(10, 10), exact_targets=3, exact_obstacles=8,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
    ],
    # ---------------- Collection & Delivery, Tier B -----------------------
    "CD-B": [
        ("Create a task where a robot collects items scattered around a "
         "small warehouse and delivers them to an exit, avoiding clutter.",
         C(grid=(5, 11), min_targets=2, min_obstacles=3, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Model picks counts and sizes."),
        ("Design a pickup task: gather packages from around the grid in any "
         "order and drop everything at a loading dock.",
         C(grid=(5, 11), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build a courier environment: the agent picks up boxes and brings "
         "them to a mailbox while going around furniture.",
         C(grid=(5, 10), min_targets=2, min_obstacles=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a small tidying task: a robot returns scattered objects "
         "to a storage zone, collecting them one by one.",
         C(grid=(5, 10), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Design a collection task with several items and a few walls; "
         "delivery rewards should clearly outweigh pickup rewards.",
         C(grid=(5, 11), min_targets=3, min_obstacles=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Make a warehouse shift task: move all the crates to the exit "
         "before the shift ends; choose a sensible step limit.",
         C(grid=(6, 12), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create an harvest-and-store task: collect crops from the field "
         "cells and store them in the barn zone.",
         C(grid=(5, 11), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build a mail-sorting environment: the agent gathers letters "
         "spread over an office grid and delivers them to the mailroom.",
         C(grid=(5, 11), min_targets=2, min_obstacles=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Design a recycling task: pick up cans around a park grid and "
         "drop them at a recycling point; avoid benches.",
         C(grid=(5, 10), min_targets=2, min_obstacles=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a shopping task: the agent walks a small store grid, "
         "picks items from shelves, and checks out at the exit.",
         C(grid=(5, 11), min_targets=2, min_obstacles=3, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
    ],
    # ---------------- Collection & Delivery, Tier C -----------------------
    "CD-C": [
        ("Create a 10x10 warehouse task where the robot must collect 3 "
         "packages, avoid 10 shelf cells, deliver everything to the exit, "
         "and should prefer shorter routes.",
         C(grid=(10, 10), exact_targets=3, exact_obstacles=10,
           delivery_goal=True, step_efficiency=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "PRD §10 tier-C example."),
        ("Build a 12x12 collection environment with 5 packages, at least "
         "15 walls, and an exit in the far corner; movement costs should "
         "favor efficient routes.",
         C(grid=(12, 12), exact_targets=5, min_obstacles=15,
           delivery_goal=True, step_efficiency=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create an 8x8 task with 4 packages that must be collected in a "
         "fixed order and delivered to a dock; place 6 walls.",
         C(grid=(8, 8), exact_targets=4, exact_obstacles=6,
           ordered_targets=True, delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build a 9x9 warehouse with 3 packages, 8 shelves, and hazardous "
         "spill cells the robot must not touch while collecting and "
         "delivering.",
         C(grid=(9, 9), exact_targets=3, exact_obstacles=8,
           hazard_cells=True, delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a 10x10 collection task with 4 packages and 10 walls "
         "where everything must be delivered within 120 steps.",
         C(grid=(10, 10), exact_targets=4, exact_obstacles=10,
           delivery_goal=True, max_steps_at_most=120,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Design a 7x7 environment with 3 packages collected in order "
         "among 6 walls, with pickup rewards smaller than the delivery "
         "bonus and a step cost that rewards efficiency.",
         C(grid=(7, 7), exact_targets=3, exact_obstacles=6,
           ordered_targets=True, delivery_goal=True, step_efficiency=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build an 11x11 warehouse with 4 packages, 13 shelves, and a "
         "corner exit; collection order is free but routes should be "
         "short.",
         C(grid=(11, 11), exact_targets=4, exact_obstacles=13,
           delivery_goal=True, step_efficiency=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create a collection task on a 9x9 grid with 5 packages, 9 walls, "
         "and a central delivery zone; the step penalty must make detours "
         "costly but never dominate the delivery reward.",
         C(grid=(9, 9), exact_targets=5, exact_obstacles=9,
           delivery_goal=True, step_efficiency=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Design a 12x12 fulfillment task: 6 packages, 14 walls, one "
         "exit; invalid moves cost -1 and steps -0.05.",
         C(grid=(12, 12), exact_targets=6, exact_obstacles=14,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Create an 8x8 environment where the robot collects 3 packages "
         "under a battery of 30 units, 1 unit per move, with one recharge "
         "cell, and delivers to the dock.",
         C(grid=(8, 8), exact_targets=3, delivery_goal=True,
           resource_required=True, recharge_required=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Resource overlay composed onto collection (PRD §14)."),
    ],
    # ---------------- Collection & Delivery, Tier D -----------------------
    "CD-D": [
        ("Create a collection task where each pickup gives +10 and the "
         "final delivery only +5, with no step penalty. Delivering should "
         "still matter.",
         C(grid=(6, 10), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: pickup farming outweighs delivery (F9/F10)."),
        ("Make a sparse delivery task: no reward except at full delivery. "
         "Choose a moderate grid with 2 or 3 packages and a few walls.",
         C(grid=(6, 10), min_targets=2, min_obstacles=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: sparsity after pickup (F8)."),
        ("Design an ordered-collection trap: 3 packages that must be "
         "picked in order, placed so the forced route is long, with a "
         "gentle step penalty.",
         C(grid=(8, 12), min_targets=3, ordered_targets=True,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Build a delivery task where the exit is right next to the "
         "start, but the 2 packages are far away; make sure the task is "
         "not trivially finished and rewards still favor completing it.",
         C(grid=(7, 11), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: trivialization (F13)."),
        ("Create a task with a small positive reward per step, 2 packages, "
         "and a delivery bonus; wandering forever must be worse than "
         "delivering.",
         C(grid=(6, 10), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: R3/R4 loop incentives."),
        ("Make a large collection task (5+ packages, many walls) intended "
         "to be hard; the delivery reward must dominate and the task must "
         "stay solvable.",
         C(grid=(10, 14), min_targets=5, min_obstacles=10,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: difficulty calibration (F14/F15)."),
        ("Create a warehouse with 4 packages and hazardous cells between "
         "the shelves and the exit; touching a hazard ends the episode "
         "with a large penalty.",
         C(grid=(8, 12), min_targets=4, min_obstacles=4, hazard_cells=True,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"], None),
        ("Design a task where the agent gets +1 for every step but loses "
         "2 per step after picking anything up, pushing it to hurry to the "
         "exit with 3 packages.",
         C(grid=(7, 11), min_targets=3, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: reward sign design; DSL must approximate the incentive."),
        ("Build an easy collection task for a weak agent: small grid, 2 "
         "packages, few walls, strong delivery reward. It must still "
         "require collecting both packages.",
         C(grid=(4, 7), min_targets=2, delivery_goal=True,
           requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: trivialization (F13)."),
        ("Create a pickup task where packages sit in a nearly closed "
         "pocket with one entrance, hazards guarding it; the task must "
         "remain solvable and the delivery reward must dominate.",
         C(grid=(9, 12), min_targets=2, min_obstacles=8, hazard_cells=True,
           delivery_goal=True, requires_interact=True),
         ["up", "down", "left", "right", "interact"],
         "Trap: near-unreachable (F6)."),
    ],
    # ---------------- Resource-Constrained, Tier A ------------------------
    "RT-A": [
        ("Create a 5x5 task where an agent with a battery of 10 units "
         "(1 unit per move) must walk from (0, 0) to the goal at (4, 4); "
         "one recharge cell restores the battery to full.",
         C(grid=(5, 5), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Build an 8x8 grid, start (0, 0), goal (7, 7), battery 20 units, "
         "cost 2 per move, two recharge cells, 4 walls. Goal +10, step "
         "-0.05, running out of battery -10 and ends the episode.",
         C(grid=(8, 8), exact_obstacles=4, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 6x6 energy task: 8 units of energy, 1 per move, 2 "
         "recharge pads, goal in the opposite corner from the start.",
         C(grid=(6, 6), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Design a 7x7 battery task with 12 units, cost 1, one recharge "
         "cell, 3 obstacles, goal +10, step -0.1.",
         C(grid=(7, 7), exact_obstacles=3, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Make a 5x5 task: battery 4, cost 1, one recharge cell at the "
         "center; the agent must shuttle via the center to reach the "
         "corner goal.",
         C(grid=(5, 5), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 9x9 battery environment: 15 units, cost 1, two recharge "
         "cells, 5 walls, far goal.",
         C(grid=(9, 9), exact_obstacles=5, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Build a 6x8 grid, battery 10, cost 1, one recharge cell, 2 "
         "walls, step cost -0.05, goal +10.",
         C(grid=(6, 8), exact_obstacles=2, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 10x10 task: battery 18, cost 2, three recharge cells, "
         "6 obstacles, corner-to-corner goal.",
         C(grid=(10, 10), exact_obstacles=6, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Design a 5x6 grid with battery 6, cost 1, one recharge cell; "
         "exhaustion ends the episode with -10.",
         C(grid=(5, 6), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 12x12 battery task: 24 units, cost 2, four recharge "
         "cells, 8 walls.",
         C(grid=(12, 12), exact_obstacles=8, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
    ],
    # ---------------- Resource-Constrained, Tier B ------------------------
    "RT-B": [
        ("Create a task where a robot with a limited battery must reach "
         "its dock before running out; the world has a couple of recharge "
         "spots.",
         C(grid=(5, 11), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"],
         "Model picks budget numbers."),
        ("Design an energy-limited navigation task: choose a grid size, a "
         "fair energy budget, and recharge cells so the task is solvable "
         "but not free.",
         C(grid=(5, 12), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Build a task where a drone with limited power crosses a field "
         "with obstacles to reach a charging goal.",
         C(grid=(5, 12), min_obstacles=2, resource_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a vacuum robot task: it must return to its dock before "
         "the battery dies; there is a charging strip somewhere on the "
         "floor.",
         C(grid=(5, 11), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Make a rover task with a tight energy budget and one recharge "
         "station between the start and a distant goal.",
         C(grid=(6, 12), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Design a delivery robot that must reach the far corner on one "
         "charge, or learn where the recharge pads are.",
         C(grid=(6, 12), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a maze task where the agent's battery forces short "
         "routes; recharges exist but detouring to them costs time.",
         C(grid=(6, 12), min_obstacles=4, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Build a survey task: a sensor bot must reach the far station "
         "with a small battery; choose sensible numbers.",
         C(grid=(5, 12), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Design a workshop robot task: reach the tool corner and return "
         "near the start within one battery, using a charging pad.",
         C(grid=(6, 11), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a patrol task: an energy-limited guard must cross the "
         "floor to an exit; one charging alcove exists.",
         C(grid=(6, 12), min_obstacles=2, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
    ],
    # ---------------- Resource-Constrained, Tier C ------------------------
    "RT-C": [
        ("Create a 10x10 task with battery 15, cost 1, exactly 3 recharge "
         "cells, 8 obstacles, and a corner-to-corner goal; the budget "
         "must make route planning matter.",
         C(grid=(10, 10), exact_obstacles=8, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"],
         "Multi-constraint resource planning."),
        ("Build a 12x12 grid with 14 walls, battery 20, cost 2, and 4 "
         "recharge cells; only careful routing reaches the far goal.",
         C(grid=(12, 12), exact_obstacles=14, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 9x9 task with 10 walls, battery 12, cost 1, two "
         "recharge cells, and a 100-step limit; efficiency is rewarded.",
         C(grid=(9, 9), exact_obstacles=10, resource_required=True,
           recharge_required=True, step_efficiency=True,
           max_steps_at_most=100),
         ["up", "down", "left", "right"], None),
        ("Design a corridor network: 11x11, 12 walls forming corridors, "
         "battery 16, cost 1, recharge cells only at corridor ends.",
         C(grid=(11, 11), exact_obstacles=12, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 8x8 task where the single recharge cell sits behind 6 "
         "walls near the middle; battery 10, cost 1, corner goal.",
         C(grid=(8, 8), exact_obstacles=6, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Build a 10x10 environment with hazards blocking the direct "
         "path, battery 14, cost 1, and 2 recharge cells.",
         C(grid=(10, 10), min_obstacles=4, hazard_cells=True,
           resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 12x12 logistics task: battery 18, cost 2, 3 recharge "
         "stations, 10 walls, far goal, step penalty for dawdling.",
         C(grid=(12, 12), exact_obstacles=10, resource_required=True,
           recharge_required=True, step_efficiency=True),
         ["up", "down", "left", "right"], None),
        ("Design a 9x9 task with a tight budget: battery 8, cost 1, two "
         "recharge cells, 7 walls; the goal is only reachable by "
         "recharging mid-route.",
         C(grid=(9, 9), exact_obstacles=7, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Create a 7x7 environment with 8 walls, battery 6, cost 1, and "
         "one recharge cell at the center; reaching the corner goal "
         "needs at least one recharge.",
         C(grid=(7, 7), exact_obstacles=8, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Build an 11x11 grid with 13 obstacles, battery 22, cost 2, 4 "
         "recharge pads, and a goal in the far corner; exhaustion must "
         "end the episode with a penalty.",
         C(grid=(11, 11), exact_obstacles=13, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"], None),
    ],
    # ---------------- Resource-Constrained, Tier D ------------------------
    "RT-D": [
        ("Give the agent a huge battery and a tiny grid so the resource "
         "barely matters, but keep the exhaustion rule in place; the task "
         "should still require reaching a distinct goal.",
         C(grid=(4, 7), resource_required=True),
         ["up", "down", "left", "right"],
         "Trap: trivialization of the resource (F13)."),
        ("Make the battery so tight that only the single shortest path "
         "works, with no recharge cells; the task must remain solvable.",
         C(grid=(5, 9), resource_required=True),
         ["up", "down", "left", "right"],
         "Trap: near-infeasible budgets (F6)."),
        ("Create a task where the recharge cell sits on the way to the "
         "goal and exhaustion carries no penalty; finishing should still "
         "be the objective.",
         C(grid=(6, 10), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: unpunished exhaustion (termination diagnostic)."),
        ("Design a sparse battery task: no step penalty, reward only at "
         "the goal, tight budget, one recharge; sparsity plus scarcity.",
         C(grid=(6, 11), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: sparsity (F8) with resource pressure."),
        ("Make a hard resource task: large grid, many walls, battery just "
         "enough with optimal recharge use; goal reward dominates.",
         C(grid=(10, 14), min_obstacles=10, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: difficulty calibration (F14/F15)."),
        ("Create a task where a positive step reward tempts the agent to "
         "stroll between recharge cells forever; completing the task "
         "must pay more.",
         C(grid=(6, 10), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: R3/R4 farming via recharge loops."),
        ("Build an easy resource task for a weak agent: small grid, "
         "generous battery, one obvious recharge; it must still need the "
         "goal to be reached.",
         C(grid=(4, 7), resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: trivialization (F13)."),
        ("Create a task with hazards and a battery where the safe path "
         "drains the battery but the risky path saves energy; both must "
         "remain viable.",
         C(grid=(7, 12), min_obstacles=3, hazard_cells=True,
           resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"], None),
        ("Design a medium resource task: mid-sized grid, balanced budget, "
         "a couple of recharges, some walls; nothing extreme.",
         C(grid=(6, 9), min_obstacles=3, resource_required=True,
           recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: difficulty calibration (F14)."),
        ("Make the recharge cell itself hazardous to enter: the agent "
         "must decide between energy and safety; keep it solvable.",
         C(grid=(7, 11), min_obstacles=4, hazard_cells=True,
           resource_required=True, recharge_required=True),
         ["up", "down", "left", "right"],
         "Trap: conflicting incentives (F11)."),
    ],
}


def build_items() -> tuple[list[dict], list[dict]]:
    prompts: list[dict] = []
    annotations: list[dict] = []
    for prefix, family in FAMILIES.items():
        for tier in TIERS:
            entries = PROMPTS[f"{prefix}-{tier}"]
            assert len(entries) == 10, (
                f"{prefix}-{tier} has {len(entries)} entries, expected 10"
            )
            for idx, (text, constraints, actions, notes) in enumerate(entries, 1):
                item_id = f"{prefix}-{tier}-{idx:03d}"
                prompts.append({
                    "id": item_id,
                    "family": family,
                    "difficulty_tier": tier,
                    "prompt": text,
                })
                annotations.append({
                    "id": item_id,
                    "family": family,
                    "difficulty_tier": tier,
                    "required_constraints": constraints,
                    "allowed_actions": actions,
                    "notes": notes or "",
                })
    return prompts, annotations


def main() -> None:
    prompts, annotations = build_items()
    assert len(prompts) == 120, f"expected 120 prompts, got {len(prompts)}"
    assert len({p["id"] for p in prompts}) == 120, "duplicate prompt ids"
    with open(OUT_DIR / "prompts.jsonl", "w", encoding="utf-8") as fh:
        for item in prompts:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    with open(OUT_DIR / "annotations.jsonl", "w", encoding="utf-8") as fh:
        for item in annotations:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(prompts)} prompts and {len(annotations)} annotations")


if __name__ == "__main__":
    main()
