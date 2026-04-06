#include <iostream>
#include <vector>
#include <map>
#include <tuple>
#include <random>
#include <algorithm>
#include <fstream>

// 1. Define the 3D State Space
struct State {
    int x, y, z;
    
    // Operator overloading is required to use this custom struct as a key in a C++ std::map
    bool operator<(const State& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
    
    bool operator==(const State& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

// 2. Define the 3D Action Space (6 Degrees of Freedom)
enum Action { UP, DOWN, LEFT, RIGHT, FORWARD, BACKWARD };
const std::vector<Action> ALL_ACTIONS = {UP, DOWN, LEFT, RIGHT, FORWARD, BACKWARD};

// 3. The 3D Environment Class
class DroneEnvironment {
private:
    int grid_size;
    State target_state;
    State obstacle_min, obstacle_max; // Defines a 3D bounding box for an obstacle

public:
    DroneEnvironment(int size, State target) : grid_size(size), target_state(target) {
        // Define a dangerous 3D obstacle zone in the middle of the room
        obstacle_min = {2, 2, 2};
        obstacle_max = {4, 4, 4};
    }

    State reset() {
        return {0, 0, 0}; // Drone always starts in the corner
    }

    // The Step function: Takes an action, updates physics, returns (next_state, reward, is_done)
    std::tuple<State, double, bool> step(State current_state, Action action) {
        State next_state = current_state;

        // Apply 3D Movement
        if (action == UP) next_state.z += 1;
        else if (action == DOWN) next_state.z -= 1;
        else if (action == LEFT) next_state.y -= 1;
        else if (action == RIGHT) next_state.y += 1;
        else if (action == FORWARD) next_state.x += 1;
        else if (action == BACKWARD) next_state.x -= 1;

        // Keep drone within the 3D grid bounds
        next_state.x = std::clamp(next_state.x, 0, grid_size - 1);
        next_state.y = std::clamp(next_state.y, 0, grid_size - 1);
        next_state.z = std::clamp(next_state.z, 0, grid_size - 1);

        // Reward logic
        if (next_state == target_state) {
            return {next_state, 100.0, true}; // Reached goal!
        }
        
        // Check if drone hit the 3D obstacle
        if (next_state.x >= obstacle_min.x && next_state.x <= obstacle_max.x &&
            next_state.y >= obstacle_min.y && next_state.y <= obstacle_max.y &&
            next_state.z >= obstacle_min.z && next_state.z <= obstacle_max.z) {
            return {next_state, -50.0, true}; // Crashed! Episode over.
        }

        return {next_state, -1.0, false}; // Small penalty for wasting time/battery
    }
};

// 4. The Q-Learning Agent
class QLearningAgent {
private:
    // Q-Table maps a State to a vector of Q-values (one for each action)
    std::map<State, std::vector<double>> q_table;
    double alpha = 0.1;   // Learning rate
    double gamma = 0.99;  // Discount factor
    double epsilon = 1.0; // Exploration rate
    double epsilon_decay = 0.995;
    double epsilon_min = 0.01;

    // Random number generation for C++
    std::mt19937 rng;
    std::uniform_real_distribution<double> dist;

    // Helper to initialize missing states in the Q-table
    void ensure_state_exists(State s) {
        if (q_table.find(s) == q_table.end()) {
            q_table[s] = std::vector<double>(6, 0.0);
        }
    }

public:
    QLearningAgent() {
        std::random_device rd;
        rng = std::mt19937(rd());
        dist = std::uniform_real_distribution<double>(0.0, 1.0);
    }

    Action choose_action(State s) {
        ensure_state_exists(s);
        
        // Explore: Take a random action
        if (dist(rng) < epsilon) {
            std::uniform_int_distribution<int> action_dist(0, 5);
            return static_cast<Action>(action_dist(rng));
        }

        // Exploit: Choose the best action from Q-table
        int best_action = 0;
        for (int i = 1; i < 6; ++i) {
            if (q_table[s][i] > q_table[s][best_action]) {
                best_action = i;
            }
        }
        return static_cast<Action>(best_action);
    }

    void learn(State state, Action action, double reward, State next_state) {
        ensure_state_exists(state);
        ensure_state_exists(next_state);

        // Find max Q-value for the next state
        double max_next_q = *std::max_element(q_table[next_state].begin(), q_table[next_state].end());

        // Bellman Equation Update
        q_table[state][action] += alpha * (reward + gamma * max_next_q - q_table[state][action]);
    }

    void decay_epsilon() {
        if (epsilon > epsilon_min) {
            epsilon *= epsilon_decay;
        }
    }
};

// 5. Main Training Loop
int main() {
    int grid_size = 10;
    State target = {9, 9, 9};
    DroneEnvironment env(grid_size, target);
    QLearningAgent agent;

    int episodes = 5000;
    std::cout << "Starting 3D Drone Training..." << std::endl;

    for (int e = 0; e < episodes; ++e) {
        State current_state = env.reset();
        bool done = false;
        double total_reward = 0.0;

        while (!done) {
            Action action = agent.choose_action(current_state);
            auto [next_state, reward, is_done] = env.step(current_state, action);
            
            agent.learn(current_state, action, reward, next_state);
            
            current_state = next_state;
            total_reward += reward;
            done =  is_done;
        }
        agent.decay_epsilon();

        // Print progress every 500 episodes
        if ((e + 1) % 500 == 0) {
            std::cout << "Episode: " << e + 1 << " | Total Reward: " << total_reward << std::endl;
        }
    }

    std::cout << "Training Complete!" << std::endl;


    
// ---------------------------------------------------------
    // 6. The Test Flight & Data Export (Inference)
    // ---------------------------------------------------------
    /* THE DOMAIN KNOWLEDGE:
       - The Environment: A 10x10x10 3D grid representing a physical room.
       - The Agent (Drone): Our Q-Learning model. It has just finished 5000 
         episodes of trial-and-error and built a Q-Table (its "brain").
       - The Obstacle: A dangerous "no-fly zone" from (2,2,2) to (4,4,4).
       
       We will now drop the drone at the start (0,0,0) and turn off its 
       ability to explore (epsilon = 0). It must use purely what it learned 
       to navigate to the target (9,9,9) and write its flight path to a file.
    */
    
    std::cout << "\n=== Commencing Final Test Flight & Exporting Data ===" << std::endl;
    
    // Open a CSV file to record the flight path
    std::ofstream outfile("drone_path.csv");
    outfile << "x,y,z\n"; // Write the CSV column headers

    State test_state = env.reset();
    bool test_done = false;
    int step_count = 0;

    // Log the starting position to the file
    outfile << test_state.x << "," << test_state.y << "," << test_state.z << "\n";

    while (!test_done && step_count < 30) {
        // Force the agent to pick the absolute best action from its Q-Table
        Action best_action = agent.choose_action(test_state); 
        auto [next_state, reward, is_done] = env.step(test_state, best_action);
        
        test_state = next_state;
        test_done = is_done;
        step_count++;

        // Log the new 3D coordinate to our CSV file
        outfile << test_state.x << "," << test_state.y << "," << test_state.z << "\n";
    }

    outfile.close(); // Save and close the file
    
    if (test_state == target) {
        std::cout << "Target Reached! Flight path saved to 'drone_path.csv'." << std::endl;
    } else {
        std::cout << "Drone crashed or got lost." << std::endl;
    }
    
    return 0;
} 