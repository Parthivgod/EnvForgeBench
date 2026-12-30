window.ENVFORGE_DEMO = [
  {
    "id": "route",
    "title": "Warehouse detour",
    "brief": "Guide a cart from the northwest dock to the southeast bay in 20 moves. Avoid 15 obstacles. Each move costs 0.1 points and arrival earns 10.",
    "spec": {
      "version": "1.0",
      "environment_type": "grid_navigation",
      "seed": 316,
      "grid": {
        "width": 7,
        "height": 7
      },
      "agent": {
        "start_mode": "fixed",
        "start_position": [
          0,
          0
        ]
      },
      "objects": {
        "obstacles": {
          "count": 15
        },
        "goal": {
          "type": "single_target",
          "position": [
            6,
            6
          ]
        }
      },
      "action_space": {
        "type": "discrete",
        "actions": [
          "up",
          "down",
          "left",
          "right"
        ]
      },
      "observation": {
        "encoding": "vector",
        "include_agent_position": true,
        "include_goal_position": true
      },
      "reward": {
        "step_cost": -0.1,
        "goal_reached": 10
      },
      "termination": {
        "success_condition": "goal_reached",
        "max_steps": 20
      }
    },
    "board": [
      "S..#.#.",
      "#.#....",
      "#.#.#.#",
      "....#.#",
      "....#..",
      "#...#.#",
      "....#.G"
    ],
    "path": [
      [
        0,
        0
      ],
      [
        1,
        0
      ],
      [
        1,
        1
      ],
      [
        1,
        2
      ],
      [
        1,
        3
      ],
      [
        2,
        3
      ],
      [
        3,
        3
      ],
      [
        3,
        2
      ],
      [
        3,
        1
      ],
      [
        4,
        1
      ],
      [
        5,
        1
      ],
      [
        5,
        2
      ],
      [
        5,
        3
      ],
      [
        5,
        4
      ],
      [
        5,
        5
      ],
      [
        5,
        6
      ],
      [
        6,
        6
      ]
    ],
    "steps": [
      {
        "action": "right",
        "position": [
          1,
          0
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          1,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          1,
          2
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          1,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          2,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          3,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "up",
        "position": [
          3,
          2
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "up",
        "position": [
          3,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          4,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          5,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          2
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          4
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          5
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          6
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          6,
          6
        ],
        "reward": 9.9,
        "terminated": true,
        "truncated": false
      }
    ],
    "shortest": 16,
    "limit": 20,
    "checks": [
      {
        "name": "Schema",
        "passed": true,
        "detail": "DSL v1.0 fields and types passed validation."
      },
      {
        "name": "Compilation",
        "passed": true,
        "detail": "Built a 7×7 Gymnasium grid."
      },
      {
        "name": "Execution",
        "passed": true,
        "detail": "Gymnasium checks and 100 sampled steps passed."
      },
      {
        "name": "Reachability",
        "passed": true,
        "detail": "BFS found a 16-step route."
      },
      {
        "name": "Step budget",
        "passed": true,
        "detail": "Shortest route needs 16 moves. Limit is 20."
      },
      {
        "name": "Termination",
        "passed": true,
        "detail": "Probe ended within 20 steps."
      },
      {
        "name": "Reward",
        "passed": true,
        "detail": "Heuristic diagnostic found no warnings."
      }
    ],
    "passed": true
  },
  {
    "id": "blocked",
    "title": "Sealed bay",
    "brief": "Move a parcel from the northwest dock to the southeast bay in 20 moves. Avoid 15 obstacles. Each move costs 0.1 points and arrival earns 10.",
    "spec": {
      "version": "1.0",
      "environment_type": "grid_navigation",
      "seed": 28,
      "grid": {
        "width": 7,
        "height": 7
      },
      "agent": {
        "start_mode": "fixed",
        "start_position": [
          0,
          0
        ]
      },
      "objects": {
        "obstacles": {
          "count": 15
        },
        "goal": {
          "type": "single_target",
          "position": [
            6,
            6
          ]
        }
      },
      "action_space": {
        "type": "discrete",
        "actions": [
          "up",
          "down",
          "left",
          "right"
        ]
      },
      "observation": {
        "encoding": "vector",
        "include_agent_position": true,
        "include_goal_position": true
      },
      "reward": {
        "step_cost": -0.1,
        "goal_reached": 10
      },
      "termination": {
        "success_condition": "goal_reached",
        "max_steps": 20
      }
    },
    "board": [
      "S.#..#.",
      ".##....",
      ".#..#..",
      ".#...#.",
      ".#...#.",
      ".#.#..#",
      "...#.#G"
    ],
    "path": [],
    "steps": [],
    "shortest": null,
    "limit": 20,
    "checks": [
      {
        "name": "Schema",
        "passed": true,
        "detail": "DSL v1.0 fields and types passed validation."
      },
      {
        "name": "Compilation",
        "passed": true,
        "detail": "Built a 7×7 Gymnasium grid."
      },
      {
        "name": "Execution",
        "passed": true,
        "detail": "Gymnasium checks and 100 sampled steps passed."
      },
      {
        "name": "Reachability",
        "passed": false,
        "detail": "UNREACHABLE_GOAL — goal (6, 6) is unreachable from start (0, 0)"
      },
      {
        "name": "Termination",
        "passed": true,
        "detail": "Probe ended within 20 steps."
      },
      {
        "name": "Reward",
        "passed": true,
        "detail": "Heuristic diagnostic found no warnings."
      }
    ],
    "passed": false
  },
  {
    "id": "budget",
    "title": "Rush delivery",
    "brief": "Take the warehouse detour again, this time with only 12 moves. Avoid 15 obstacles. Each move costs 0.1 points and arrival earns 10.",
    "spec": {
      "version": "1.0",
      "environment_type": "grid_navigation",
      "seed": 316,
      "grid": {
        "width": 7,
        "height": 7
      },
      "agent": {
        "start_mode": "fixed",
        "start_position": [
          0,
          0
        ]
      },
      "objects": {
        "obstacles": {
          "count": 15
        },
        "goal": {
          "type": "single_target",
          "position": [
            6,
            6
          ]
        }
      },
      "action_space": {
        "type": "discrete",
        "actions": [
          "up",
          "down",
          "left",
          "right"
        ]
      },
      "observation": {
        "encoding": "vector",
        "include_agent_position": true,
        "include_goal_position": true
      },
      "reward": {
        "step_cost": -0.1,
        "goal_reached": 10
      },
      "termination": {
        "success_condition": "goal_reached",
        "max_steps": 12
      }
    },
    "board": [
      "S..#.#.",
      "#.#....",
      "#.#.#.#",
      "....#.#",
      "....#..",
      "#...#.#",
      "....#.G"
    ],
    "path": [
      [
        0,
        0
      ],
      [
        1,
        0
      ],
      [
        1,
        1
      ],
      [
        1,
        2
      ],
      [
        1,
        3
      ],
      [
        2,
        3
      ],
      [
        3,
        3
      ],
      [
        3,
        2
      ],
      [
        3,
        1
      ],
      [
        4,
        1
      ],
      [
        5,
        1
      ],
      [
        5,
        2
      ],
      [
        5,
        3
      ],
      [
        5,
        4
      ],
      [
        5,
        5
      ],
      [
        5,
        6
      ],
      [
        6,
        6
      ]
    ],
    "steps": [
      {
        "action": "right",
        "position": [
          1,
          0
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          1,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          1,
          2
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          1,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          2,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          3,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "up",
        "position": [
          3,
          2
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "up",
        "position": [
          3,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          4,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "right",
        "position": [
          5,
          1
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          2
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": false
      },
      {
        "action": "down",
        "position": [
          5,
          3
        ],
        "reward": -0.1,
        "terminated": false,
        "truncated": true
      }
    ],
    "shortest": 16,
    "limit": 12,
    "checks": [
      {
        "name": "Schema",
        "passed": true,
        "detail": "DSL v1.0 fields and types passed validation."
      },
      {
        "name": "Compilation",
        "passed": true,
        "detail": "Built a 7×7 Gymnasium grid."
      },
      {
        "name": "Execution",
        "passed": true,
        "detail": "Gymnasium checks and 100 sampled steps passed."
      },
      {
        "name": "Reachability",
        "passed": true,
        "detail": "BFS found a 16-step route."
      },
      {
        "name": "Step budget",
        "passed": false,
        "detail": "Shortest route needs 16 moves. Limit is 12."
      },
      {
        "name": "Termination",
        "passed": true,
        "detail": "Probe ended within 12 steps."
      },
      {
        "name": "Reward",
        "passed": true,
        "detail": "Heuristic diagnostic found no warnings."
      }
    ],
    "passed": false
  }
];
