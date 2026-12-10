# Training an 8-DoF Quadruped to Walk using Reinforcement Learning

An eight-servo quadruped robot learns to walk toward a goal in simulation using Proximal Policy Optimisation (PPO). The trained policy is then run on the real robot, which is driven over USB serial by an ESP32-S2 mini board.



https://github.com/user-attachments/assets/b00f0527-dcb2-4746-922c-a6afd28a4040





---

## How it works

- **Simulation:** the robot is simulated on the GPU with MuJoCo Warp (MJX) and the Brax interface, so thousands of robots train in parallel on one laptop GPU.
- **Actions:** the policy outputs small offsets from the standing pose, passed through a leaky integrator, so the servo targets stay smooth.
- **Reward:** a weighted sum of task terms (moving toward the goal, staying upright) multiplied by an exponential of the penalty terms. This keeps the reward non-negative, so falling is never rewarded.
- **Gait:** a gait clock (sine and cosine of the gait phase) is part of the observation and rewards a slow crawl, one foot at a time.
- **Algorithm:** PPO with an asymmetric critic. The critic sees extra simulator-only information, while the actor sees only what the hardware has.
- **Hardware:** the same program that runs the policy in the viewer sends the servo angles to the robot every 20 ms.

---

## Files

| File | Purpose |
|---|---|
| `sesame_env.py` | Batched GPU environment: observations, actions, gait clock, reward, resets |
| `sesame_mjx.xml` | Physics model of the robot, used for training |
| `sesame_viz.xml` | The same robot with full meshes, used for the viewer |
| `meshes/` | STL files for each part (R1-R4, L1-L4, covers, frame) |
| `train.py` | Trains the PPO policy |
| `play.py` | Shows a trained policy in the viewer, evaluates it, and can send angles to the robot |
| `send_angles.py` | Sends servo angles to the ESP32-S2 (standing pose, single-servo test, chosen angles) |
| `requirements.txt` | Tested library versions |
| `__init__.py` | Makes the folder a Python package |

---

## Setup

The code must sit in a folder named `sesame_gpu`, because it is run as a Python module from the folder that contains it.

```
sesame_gpu/
    sesame_env.py, train.py, play.py, ...
runs/                 (created by training)
```

Create and activate a virtual environment, then install JAX with CUDA support first and the remaining libraries after it:

```
python3 -m venv venv
source venv/bin/activate
pip install "jax[cuda12]==0.7.2"
pip install -r sesame_gpu/requirements.txt
```

Tested with MuJoCo 4.0.1, MJX 4.0.1, Warp 1.18.0, Brax 0.14.2 and Flax 0.11.2, on an Ubuntu laptop with an RTX 3050 (4 GB).

---

## Training

Run from the folder that contains `sesame_gpu/`:

```
python -m sesame_gpu.train --num-envs 4096 --timesteps 100000000 --out runs/run1
```

A quick test that everything works:

```
python -m sesame_gpu.train --smoke
```

The first start compiles the simulator, which can take a few minutes. The policy is saved as `runs/run1/params.pkl`. With 4096 robots, 100 million steps take about 16 minutes on the RTX 3050 laptop.

---

## Testing a trained policy

Watch it in the MuJoCo viewer:

```
python -m sesame_gpu.play --params runs/run1/params.pkl
```

Evaluate it with numbers only, without a window (for example 64 robots):

```
python -m sesame_gpu.play --params runs/run1/params.pkl --eval 64
```

Useful option: `--slowdown 2` plays the viewer at half speed.

---


https://github.com/user-attachments/assets/1b16cb8c-5d07-4d7e-b8ba-3acc4ad6d55a






## Running on the real robot
<img width="573" height="511" alt="image" src="https://github.com/user-attachments/assets/d25c6bfb-65b2-4e66-8d79-d6ed6a4b6f3f" />
<img width="610" height="608" alt="image" src="https://github.com/user-attachments/assets/6a2d3cd2-2544-4a80-8caf-a1e8f9d42c82" />
<img width="523" height="530" alt="image" src="https://github.com/user-attachments/assets/e23efa0b-6c35-4441-bca6-d0af915adf44" />
<img width="495" height="498" alt="image" src="https://github.com/user-attachments/assets/c1d1b2e6-fd67-447f-a147-14fe77f63175" />

### Electronics

- Controller: ESP32-S2 mini, programmed in the Arduino environment with the ESP32Servo library.
- Eight servos, one per output pin, driven with a 50 Hz pulse (732 microseconds = 0 degrees, 2929 microseconds = 180 degrees).
- The board is connected to the laptop with a USB data cable (serial, 115200 baud).

| Index | Servo | Joint | GPIO | Standing angle | Min | Max |
|---|---|---|---|---|---|---|
| 0 | R1 | Front right hip | 1 | 135 | 45 | 180 |
| 1 | R2 | Rear right hip | 2 | 45 | 0 | 135 |
| 2 | L1 | Front left hip | 4 | 45 | 0 | 135 |
| 3 | L2 | Rear left hip | 6 | 135 | 45 | 180 |
| 4 | R4 | Rear right knee | 8 | 0 | 0 | 180 |
| 5 | R3 | Front right knee | 10 | 180 | 0 | 180 |
| 6 | L3 | Front left knee | 13 | 0 | 0 | 180 |
| 7 | L4 | Rear left knee | 14 | 180 | 0 | 180 |

### Serial protocol

The laptop sends one line every 20 ms with eight angles in degrees, in the index order above, for example the standing pose:

```
135,45,45,135,0,180,0,180
```

The firmware ignores any line that does not have exactly eight numbers, limits each angle to the safe range above, moves a servo by at most 8 degrees per 20 ms step, holds the last position if no line arrives for one second, and moves to the standing pose at start-up.

### Steps

1. Find the port with the robot plugged in (it is usually `/dev/ttyACM0`):

   ```
   ls /dev/ttyACM* /dev/ttyUSB*
   ```

   If you get "Permission denied", run `sudo chmod 666 /dev/ttyACM0`, or add yourself to the `dialout` group with `sudo usermod -aG dialout $USER` and log in again.

2. Close the Arduino IDE or any serial monitor, then test the link with the standing pose:

   ```
   python sesame_gpu/send_angles.py --port /dev/ttyACM0 --stand
   ```

   Other tests: `--sweep 0` moves one servo slowly by plus or minus 15 degrees (change 0 to 1-7 for the others), and `--angles 135,45,45,135,0,180,0,180` sends chosen angles. `--port print` only prints the lines without sending anything.

3. Run the policy in the viewer and on the robot together:

   ```
   python -m sesame_gpu.play --params runs/run1/params.pkl --serial /dev/ttyACM0 --slowdown 2
   ```

   Use `--serial print` to see the angle lines without sending them.

### Notes and safety

- The robot has no IMU, so nothing is sent back from the robot. The policy inputs come from the simulation, and the robot follows it open loop. Small errors can build up, so keep it on level ground, near the laptop and with your hand near the power switch.
- The delay of the serial link, servo lag and gear backlash are not modelled in the simulation, apart from the randomisation of the servo gain during training.
- The trained policy files (`params.pkl`) are not included in this repository.

---

## Acknowledgements

The robot's mechanical design (the 3D-printed parts in `meshes/`) and the hardware it is built around come from the open-source Sesame Robot project, created by Dorian Todd: https://github.com/dorianborian/sesame-robot (Apache-2.0 licence). The simulation environment, reward, training and deployment code in this repository were written for this project.

Built with MuJoCo, MuJoCo Warp, Brax, JAX and Flax.
