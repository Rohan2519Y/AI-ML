RIGHT = 0
DOWN = 1

S0 = 0
S1 = 1
S2 = 2
S3 = 3
GOAL = 4

Q = [
    [0.0, 0.0], 
    [0.0, 0.0], 
    [0.0, 0.0], 
    [0.0, 0.0], 
    [0.0, 0.0] 
]

aplha = 0.5
gamma = 0.9

action = [RIGHT, DOWN, RIGHT, RIGHT, RIGHT]

state = S0

print("Step-by-step Sarsa \n")

for step, action in enumerate(actions):
    if state == S0 and action == RIGHT:
        next_state = S0
        reward = -10
        print("S0 -- Right --> Wall")

    elif state == S0 and action == DOWN:
        next_state = S1
        reward = -1
        print("S0 -- Down --> S1")

    elif state == S1 and action == RIGHT:
        next_state = S2
        reward = -1
        print("S1 -- Right --> S2")

    elif state == S2 and action == RIGHT:
        next_state = S3
        reward = -1
        print("S2 -- Right --> S3")

    elif state == S3 and action == RIGHT:
        next_state = GOAL
        reward = 10
        print("S3 -- Right --> GOAL")

    else:
        print("Invalid action")
        break

    old_q = Q[state][action]

    if next_state == GOAL:
        future_q = 0.0
    else:
        next_action = action[step + 1]
        future_q = Q[next_state][next_action]

    new_q = old_q + aplha * (reward + gamma * future_q - old_q)

    Q[state][action] = new_q

    print("Reward : ", reward)
    print("Old Q-Value : ", old_q)
    print("Future Q-value : ", future_q)
    print("New Q-value : ", round(new_q, 2))
    print("-" * 30)