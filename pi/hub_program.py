# Pybricks program for the car's hub (upload with Pybricks Code, https://code.pybricks.com, then
# DISCONNECT Pybricks Code so the Pi can connect). T5 version of the team's program (2026-12-06).
#
# Same commands as before, so the scripts in ~/Lego on the Pi keep working:
#   4 ASCII bytes each on stdin: f### forward power %, b### backward power %, l### / r### steer left /
#   right % of the steering range Car() finds at start, c000 straight, a000 end the program.
# Telemetry on stdout, one line each:
#   "rdy" once at start;
#   "ack:<cmd>:<hub ms>" right after each command is read (the Pi times the round trip with it);
#   "DATA:<rear deg/s>:<steer deg>:<front deg/s>:<yaw rate deg/s>:<heading deg>:<battery mV>:<power %>:<hub ms>"
#   every TELEMETRY_MS. The first two fields are the old ones (lego_bridge_real.py reads only those).
# Changes from the team's original:
#   1. Watchdog: if the car is driving and no command has come for WATCHDOG_MS, power goes to 0. The Pi
#      loop sends a command every 100 ms, so this only triggers if the Pi or BLE stops. The old program
#      kept the last power forever.
#   2. Commands that arrive together ("f045l030" in one BLE write) are handled one after the other.
#   3. Telemetry every 50 ms, more fields (front motor, IMU, battery, power, hub clock), one line each.
# Rack test with the old program (wheels in the air): l100 -> steering motor -111 deg (wheels left),
# r100 -> +113, l050 -> -59; f030 -> rear motor 505 deg/s, f060 -> 813, b030 -> -500.

from pybricks.hubs import ThisHub
from pybricks.parameters import Axis, Direction, Port
from pybricks.pupdevices import Motor
from pybricks.robotics import Car
from pybricks.tools import StopWatch, wait
from uselect import poll
from usys import stdin, stdout

WATCHDOG_MS = 500
TELEMETRY_MS = 50

hub = ThisHub()
keyboard = poll()
keyboard.register(stdin)

steering = Motor(Port.D, Direction.CLOCKWISE)
front = Motor(Port.B, Direction.CLOCKWISE)
rear = Motor(Port.A, Direction.CLOCKWISE)
car = Car(steering, [front, rear])


def imu():
    try:
        return hub.imu.angular_velocity(Axis.Z), hub.imu.heading()
    except Exception:          # a hub without an IMU
        return 0, 0


watch = StopWatch()
last_send = -1000
last_cmd = 0
power = 0

stdout.buffer.write(b"rdy\n")
while True:
    now = watch.time()
    if keyboard.poll(0):
        raw = stdin.buffer.read(4)
        last_cmd = watch.time()
        try:
            text = str(raw, "utf-8")
            cmd, data = text[0], int(text[1:])
        except (ValueError, IndexError):
            text, cmd, data = "????", "?", 0
        if cmd == "f":
            power = data
            car.drive_power(power)
        elif cmd == "b":
            power = -data
            car.drive_power(power)
        elif cmd == "r":
            car.steer(data)
        elif cmd == "l":
            car.steer(-data)
        elif cmd == "c":
            car.steer(0)
        elif cmd == "a":
            break
        else:                       # anything unexpected: stop
            power = 0
            car.drive_power(0)
        print("ack:{}:{}".format(text, last_cmd))
        continue                    # handle a queued command right away
    if power != 0 and now - last_cmd > WATCHDOG_MS:
        power = 0
        car.drive_power(0)
    if now - last_send >= TELEMETRY_MS:
        yaw_rate, heading = imu()
        print("DATA:{}:{}:{}:{}:{}:{}:{}:{}".format(rear.speed(), steering.angle(), front.speed(), yaw_rate,
                                                  heading, hub.battery.voltage(), power, now))
        last_send = now
    wait(5)

car.drive_power(0)
car.steer(0)
