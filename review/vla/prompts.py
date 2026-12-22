"""Language instructions and dataset layout shared by SmolVLA and pi0.5."""
PROMPTS = {
    "maniskill": {"pull": "Pull the cube to the goal region.",
                  "push": "Push the cube to the goal region.",
                  "roll_ball": "Roll the ball to the goal region."},
    "robomimic": {"lift": "Lift the cube.",
                  "can": "Pick up the can and place it in the target bin.",
                  "square": "Insert the square nut onto the square peg."},
}
CHUNK = 50  # actions predicted and executed before replanning
