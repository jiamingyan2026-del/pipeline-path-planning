# routing_env.py
# 二维发动机展开环境：横轴 theta，纵轴 z

import numpy as np
import matplotlib.pyplot as plt


class RoutingEnv:
    def __init__(self, width=360, height=300):
        self.width = width
        self.height = height
        self.grid = np.zeros((self.height, self.width), dtype=np.uint8)
        self.start = None
        self.goal = None
        self.obstacles = []

    def add_obstacle(self, x, y, w, h):
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(self.width, int(x + w))
        y2 = min(self.height, int(y + h))

        self.grid[y1:y2, x1:x2] = 1
        self.obstacles.append((x1, y1, x2 - x1, y2 - y1))

    def inflate_obstacles(self, radius):
        inflated_grid = self.grid.copy()
        obstacle_points = np.argwhere(self.grid == 1)

        for y, x in obstacle_points:
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    nx = x + dx
                    ny = y + dy

                    if 0 <= nx < self.width and 0 <= ny < self.height:
                        if dx * dx + dy * dy <= radius * radius:
                            inflated_grid[ny, nx] = 1

        self.grid = inflated_grid

    def set_start_goal(self, start, goal):
        self.start = start
        self.goal = goal

    def is_free(self, point):
        x, y = point
        x = int(round(x))
        y = int(round(y))

        if x < 0 or x >= self.width:
            return False
        if y < 0 or y >= self.height:
            return False

        return self.grid[y, x] == 0

    def obstacle_distance_cost(self, point, safe_dist=25, weight=3.0):
        """
        离障碍越近，代价越大。
        safe_dist: 希望保持的安全距离
        weight: 安全距离惩罚权重
        """
        x, y = point
        x = int(round(x))
        y = int(round(y))

        min_dist = safe_dist

        x1 = max(0, x - safe_dist)
        x2 = min(self.width, x + safe_dist + 1)

        y1 = max(0, y - safe_dist)
        y2 = min(self.height, y + safe_dist + 1)

        for ny in range(y1, y2):
            for nx in range(x1, x2):
                if self.grid[ny, nx] == 1:
                    dist = ((x - nx) ** 2 + (y - ny) ** 2) ** 0.5

                    if dist < min_dist:
                        min_dist = dist

        cost = max(0, safe_dist - min_dist)
        return cost * weight

    def show(self):
        plt.figure(figsize=(10, 6))
        plt.imshow(self.grid, cmap="gray_r", origin="upper")

        if self.start is not None:
            plt.scatter(self.start[0], self.start[1], marker="o", s=80, label="Start")

        if self.goal is not None:
            plt.scatter(self.goal[0], self.goal[1], marker="*", s=120, label="Goal")

        plt.xlabel("theta / degree")
        plt.ylabel("z / mm")
        plt.title("2D Developed Aero-engine Routing Environment")
        plt.legend()
        plt.grid(True)
        plt.show()


if __name__ == "__main__":
    env = RoutingEnv(width=360, height=300)

    env.add_obstacle(40, 80, 30, 40)
    env.add_obstacle(120, 130, 40, 50)
    env.add_obstacle(220, 180, 50, 35)

    env.inflate_obstacles(radius=8)

    env.set_start_goal(start=(20, 50), goal=(320, 250))

    env.show()