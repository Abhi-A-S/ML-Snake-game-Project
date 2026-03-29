import pygame
import random
from enum import Enum
from collections import namedtuple
import numpy as np

pygame.init() # Initialize pygame modules
font = pygame.font.Font("arial.ttf", 25) # Load font for displaying text

# Define the possible directions for the snake
class Direction(Enum):
    RIGHT = 1
    LEFT = 2
    UP = 3
    DOWN = 4

# Define a simple tuple to represent a point (x, y coordinates)
Point = namedtuple("Point", "x, y")

# Define RGB colors used in the game
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
RED = (255, 87, 87)
GOLD = (255, 215, 0)
ONYX = (53, 56, 57)
INDIAGREEN = (19, 139, 8)

# Colors for the grassy background
GRASS_LIGHT = (34, 120, 34)
GRASS_DARK = (25, 120, 25)
BACKGROUND_COLOR = GRASS_LIGHT

# Colors for obstacles (rocks)
OBSTACLE_COLOR = (117, 117, 117)
ROCK_DARK = (90, 90, 90)
ROCK_HIGHLIGHT = (150, 150, 150)
SHADOW_COLOR = (20, 80, 20)
GRID_COLOR = (40, 40, 40)

# Colors for the snake
SNAKE_BODY_COLOR = (66, 135, 245)
SNAKE_HEAD_COLOR = (20, 90, 200)
SNAKE_BORDER_COLOR = (220, 220, 220)

# Colors for food stems
BROWN_STEM_COLOR = (139, 69, 19)
DARK_GOLD_STEM_COLOR = (184, 134, 11)

# Colors for snake eyes
EYE_COLOR = WHITE
PUPIL_COLOR = BLACK

BLOCK_SIZE = 25 # Size of each block (snake segment, food, obstacle)
SPEED = 86400


class SnakeGameAI:
    POINTS_PER_LEVEL = 64 # Points needed to advance to the next level

    def __init__(self, w=800, h=800):
        self.w = w
        self.h = h
        self.display = pygame.display.set_mode((self.w, self.h))
        pygame.display.set_caption("Snake")
        self.clock = pygame.time.Clock()
        self.reset()


    def reset(self):
        self._create_background()
        self.direction = Direction.RIGHT # Initial snake direction

        # Initialize snake with 3 segments
        self.head = Point(self.w / 2, self.h / 2) # Initial head position (center of screen)
        self.snake = [
            self.head,
            Point(self.head.x - BLOCK_SIZE, self.head.y), # Second segment
            Point(self.head.x - (2 * BLOCK_SIZE), self.head.y), # Third segment
        ]

        self.obstacles = [] # List to store obstacle positions

        # Score and level initialization
        self.score = 0
        self.level = 1 + (self.score // SnakeGameAI.POINTS_PER_LEVEL) # Calculate initial level

        self._create_obstacles()
        self._generate_obstacle_textures()
        self._draw_obstacles()

        self._update_score()
        self.food = None
        self.special_food = Point(-1, -1) # Special food not placed initially
        self._place_food()
        self._update_food()
        self.frames_without_food = 0 # Counter for frames since last food eaten

        # Initialize reward components
        self.proximity_reward = 0
        self.hunger_penalty = 0
        self.spinning_penalty = 0
        self.special_food_is_far = 0 # Flag to indicate if special food is effectively far

    def _create_obstacles(self):
        # Calculate number of obstacles based on game dimensions and level
        base_obstacle_count = (self.w + self.h) // BLOCK_SIZE // 12
        additional_obstacles_per_level = base_obstacle_count

        n = base_obstacle_count + (self.level - 1) * additional_obstacles_per_level
        n = max(0, n) # Ensure obstacle count is not negative

        # Cap the number of obstacles to a percentage of the total grid area
        max_grid_cells = (self.w // BLOCK_SIZE) * (self.h // BLOCK_SIZE)
        max_allowed_obstacles = int(max_grid_cells * 0.20)
        n = min(n, max_allowed_obstacles)

        self.obstacles = [] # Clear existing obstacles
        for _ in range(n):
            x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
            obstacle = Point(x, y)

            # Ensure obstacle doesn't spawn on snake's initial position or existing obstacles
            if obstacle not in self.snake and obstacle not in self.obstacles:
                self.obstacles.append(obstacle)

    # Generate visual textures/variations for obstacles to make them look more natural
    def _generate_obstacle_textures(self):
        self.obstacle_textures = []
        self.obstacle_corners = []

        for _ in range(len(self.obstacles)):
            # Generate random textures (small ellipses) inside the obstacle block
            textures = []
            for _ in range(3): # Generate 3 texture spots per obstacle
                offset_x = random.randint(3, BLOCK_SIZE - 6)
                offset_y = random.randint(3, BLOCK_SIZE - 6)
                size = random.randint(4, 8)
                textures.append((offset_x, offset_y, size))
            self.obstacle_textures.append(textures)

            # Generate random corner cuts to make obstacles look less square
            corners = []
            for _ in range(random.randint(1, 2)): # Add 1 or 2 corner variations per obstacle
                corner = random.randint(0, 3) # Choose a random corner (0=top-left, 1=top-right, 2=bottom-right, 3=bottom-left)
                size = random.randint(5, 8) # Size of the corner cut
                corners.append((corner, size))

            self.obstacle_corners.append(corners)

    def _place_food(self):
        x = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        y = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
        self.food = Point(x, y)

        if self.food in self.snake or self.food in self.obstacles:
            self._place_food()

        # Place special food randomly with a 20% probability if not already present
        if random.random() < 0.2 and self.special_food == Point(-1, -1):
            fx, fy = x, y

            # Ensure special food doesn't spawn on regular food, snake, or obstacles
            while (
                Point(fx, fy) == self.food
                or Point(fx, fy) in self.snake
                or Point(fx, fy) in self.obstacles
            ):
                fx = random.randint(0, (self.w - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
                fy = random.randint(0, (self.h - BLOCK_SIZE) // BLOCK_SIZE) * BLOCK_SIZE
                
            self.special_food = Point(fx, fy)

    def play_step(self, action):
        self.frames_without_food += 1

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                quit()

        # 1. Move the snake based on the chosen action
        self._move(action)
        self.snake.insert(0, self.head)

        # 2. Check if the game is over and determine the reward
        reward = 0
        game_over = False
        snake_length = len(self.snake)
        environment_area = self.w * self.h // BLOCK_SIZE**2
        
        max_frames_without_food = (
            64 * snake_length if snake_length < 16 else environment_area
        )
        overflow = self.frames_without_food > max_frames_without_food # Check if hunger timeout occurred

        # Game is over if collision occurs or hunger timeout is reached
        if self.is_collision() or overflow:
            game_over = True
            reward = -100 if overflow else -10
            return reward, game_over, self.score

        # Calculate distances to food for reward shaping (encouraging movement towards food)
        prev_head = self.snake[1] if len(self.snake) > 1 else self.snake[0] # Get the previous head position
        prev_distance_to_food = abs(prev_head.x - self.food.x) + abs(
            prev_head.y - self.food.y
        ) # Manhattan distance to regular food before the move
        new_distance_to_food = abs(self.head.x - self.food.x) + abs(
            self.head.y - self.food.y
        ) # Manhattan distance to regular food after the move

        special_food_reward = 0
        # Calculate distances to special food if it exists for special food reward shaping
        if self.special_food != Point(-1, -1):
            prev_distance_to_special = abs(prev_head.x - self.special_food.x) + abs(
                prev_head.y - self.special_food.y
            ) # Manhattan distance to special food before the move
            new_distance_to_special = abs(self.head.x - self.special_food.x) + abs(
                self.head.y - self.special_food.y
            ) # Manhattan distance to special food after the move

            # Assign reward/penalty based on movement towards/away from special food
            if new_distance_to_special < prev_distance_to_special:
                special_food_reward = 0.15 # Reward for moving closer to special food
            else:
                special_food_reward = -0.05 # Penalty for moving away from special food

        # 3. Place new food or handle eating food
        if self.head == self.food: # Check if snake ate regular food
            self.score += 1

            old_level = self.level
            self.level = 1 + (self.score // SnakeGameAI.POINTS_PER_LEVEL) # Update level based on score

            # Regenerate obstacles if level changed
            if old_level != self.level:
                self._create_obstacles()
                self._generate_obstacle_textures()

            reward = 10
            self._place_food()
            self.frames_without_food = 0
        elif self.head == self.special_food: # Check if snake ate special food
            self.score += 5
            old_level = self.level
            self.level = 1 + (self.score // SnakeGameAI.POINTS_PER_LEVEL)
            if old_level != self.level:
                self._create_obstacles()
                self._generate_obstacle_textures()
            reward = 50
            self.special_food = Point(-1, -1) # Remove special food after eating
            self.frames_without_food = 0 # Reset hunger timer
        else: # If no food was eaten, remove the tail segment (snake moves)
            self.tail = self.snake.pop()
            
            hunger_penalty = -0.01 * (
                1 + self.frames_without_food / max_frames_without_food
            )
            self.hunger_penalty = hunger_penalty

            # Calculate proximity reward/penalty for regular food based on distance change
            if new_distance_to_food < prev_distance_to_food:
                proximity_reward = 2 # Reward for moving closer to regular food
            else:
                proximity_reward = -2 # Penalty for moving away from regular food
            self.proximity_reward = proximity_reward

            # Calculate penalty for spinning in place (repeatedly visiting same recent positions)
            last_positions = self.snake[: min(10, len(self.snake))] # Check the last 10 positions of the snake
            unique_positions = set((pos.x, pos.y) for pos in last_positions) # Get unique positions
            repeats = len(last_positions) - len(unique_positions)
            spinning_penalty = -2.0 * repeats
            self.spinning_penalty = spinning_penalty

            # Calculate normalized distance and angle to food and special food for state representation
            max_dist = self.w + self.h # Maximum possible Manhattan distance
            self.norm_dist_to_food = new_distance_to_food / max_dist # Normalize distance to regular food
            self.norm_dist_to_special = 1.0 # Default normalized distance if no special food
            self.angle_to_food = 0.0
            self.angle_to_special = 0.0

            if self.food: # Calculate angle to regular food if it exists
                dx = self.food.x - self.head.x
                dy = self.food.y - self.head.y
                self.angle_to_food = np.arctan2(dy, dx) / np.pi

            if self.special_food != Point(-1, -1): # Calculate angle to special food if it exists
                new_distance_to_special = abs(self.head.x - self.special_food.x) + abs(
                    self.head.y - self.special_food.y
                )
                self.norm_dist_to_special = new_distance_to_special / max_dist
                dxs = self.special_food.x - self.head.x
                dys = self.special_food.y - self.head.y
                self.angle_to_special = np.arctan2(dys, dxs) / np.pi

            # Prioritize movement based on effective distance to regular vs special food
            if self.special_food != Point(-1, -1):
                dist_to_regular = new_distance_to_food
                dist_to_special = new_distance_to_special

                # Effective distance for special food is weighted (since it's worth more points)
                effective_dist_to_special = dist_to_special / 5
                self.effective_dist_to_special = effective_dist_to_special
                self.dist_to_regular = dist_to_regular
                self.special_food_is_far = (
                    self.effective_dist_to_special > self.dist_to_regular
                ) # Check if special food is effectively farther than regular food

                # If regular food is effectively closer or equal, ignore special food proximity reward
                if dist_to_regular <= effective_dist_to_special:
                    special_food_reward = 0
                # Otherwise, ignore regular food proximity reward and prioritize special food
                else:
                    proximity_reward = 0

            # Calculate total reward for this step by summing up all reward components
            reward = (
                proximity_reward
                + hunger_penalty
                + spinning_penalty
                + special_food_reward
            )

        # 4. Update UI and game clock
        self._update_ui()
        self.clock.tick(SPEED)

        return reward, game_over, self.score

    # Check for collision with snake body or obstacles
    def is_collision(self, pt=None):
        if pt is None:
            pt = self.head
        if pt in self.snake[1:]:
            return True
        if pt in self.obstacles:
            return True
        return False

    def _create_background(self):
        self.display.fill(BACKGROUND_COLOR) # Fill the background with the base color

        # Draw the checkerboard pattern by alternating darker grass color
        for x in range(0, self.w, BLOCK_SIZE):
            for y in range(0, self.h, BLOCK_SIZE):
                if (x // BLOCK_SIZE + y // BLOCK_SIZE) % 2 == 0:
                    grass_rect = pygame.Rect(x, y, BLOCK_SIZE, BLOCK_SIZE)
                    pygame.draw.rect(self.display, GRASS_DARK, grass_rect)

    def _draw_obstacles(self):
        for i, obstacle in enumerate(self.obstacles):
            # Draw a shadow first for a 3D effect
            shadow_offset = 3
            shadow_rect = pygame.Rect(
                obstacle.x + shadow_offset,
                obstacle.y + shadow_offset,
                BLOCK_SIZE,
                BLOCK_SIZE,
            )

            # Create a semi-transparent surface for the shadow
            s = pygame.Surface((BLOCK_SIZE, BLOCK_SIZE), pygame.SRCALPHA)
            s.fill((0, 0, 0, 100)) # Semi-transparent black (RGBA)
            self.display.blit(
                s, (obstacle.x + shadow_offset, obstacle.y + shadow_offset)
            ) # Draw the shadow on the display

            # Draw the base obstacle shape (filled rectangle)
            rect = pygame.Rect(obstacle.x, obstacle.y, BLOCK_SIZE, BLOCK_SIZE)
            pygame.draw.rect(self.display, OBSTACLE_COLOR, rect)

            # Draw random corner variations if they exist to make obstacles look less uniformly square
            if hasattr(self, "obstacle_corners") and i < len(self.obstacle_corners):
                for corner, size in self.obstacle_corners[i]:
                    # Draw a corner cut filled with the background color to blend in
                    if corner == 0: # Top-left corner
                        corner_rect = pygame.Rect(obstacle.x, obstacle.y, size, size)
                        pygame.draw.rect(self.display, BACKGROUND_COLOR, corner_rect)
                    elif corner == 1: # Top-right corner
                        corner_rect = pygame.Rect(
                            obstacle.x + BLOCK_SIZE - size, obstacle.y, size, size
                        )
                        pygame.draw.rect(self.display, BACKGROUND_COLOR, corner_rect)
                    elif corner == 2: # Bottom-right corner
                        corner_rect = pygame.Rect(
                            obstacle.x + BLOCK_SIZE - size,
                            obstacle.y + BLOCK_SIZE - size,
                            size,
                            size,
                        )
                        pygame.draw.rect(self.display, BACKGROUND_COLOR, corner_rect)
                    else: # Bottom-left corner
                        corner_rect = pygame.Rect(
                            obstacle.x, obstacle.y + BLOCK_SIZE - size, size, size
                        )
                        pygame.draw.rect(self.display, BACKGROUND_COLOR, corner_rect)

            # Draw random textures (small ellipses) on the obstacle if they exist
            if hasattr(self, "obstacle_textures") and i < len(self.obstacle_textures):
                for offset_x, offset_y, size in self.obstacle_textures[i]:
                    texture_rect = pygame.Rect(
                        obstacle.x + offset_x, obstacle.y + offset_y, size, size
                    )
                    pygame.draw.ellipse(self.display, ROCK_DARK, texture_rect)

            # Add highlights to give a slight 3D effect
            highlight_rect = pygame.Rect(obstacle.x + 2, obstacle.y + 2, 5, 5)
            pygame.draw.ellipse(self.display, ROCK_HIGHLIGHT, highlight_rect)

            # Draw a subtle darker border around the obstacle
            pygame.draw.rect(self.display, ROCK_DARK, rect, 2)

    # Draw the regular food item (apple)
    def _update_food(self):
        food_rect = pygame.Rect(self.food.x, self.food.y, BLOCK_SIZE, BLOCK_SIZE)
        pygame.draw.ellipse(self.display, RED, food_rect)

        # Draw the apple stem
        stem_width = BLOCK_SIZE // 5
        stem_height = BLOCK_SIZE // 4
        stem_x = self.food.x + (BLOCK_SIZE // 2) - (stem_width // 2)
        stem_y = self.food.y - stem_height + (BLOCK_SIZE // 10)
        stem_rect = pygame.Rect(stem_x, stem_y, stem_width, stem_height)
        pygame.draw.rect(self.display, BROWN_STEM_COLOR, stem_rect)

    # Draw the special food item (golden apple) if it exists
    def _update_special_food(self):
        if self.special_food != Point(-1, -1):
            special_food_rect = pygame.Rect(
                self.special_food.x, self.special_food.y, BLOCK_SIZE, BLOCK_SIZE
            )
            pygame.draw.ellipse(self.display, GOLD, special_food_rect)
            pygame.draw.ellipse(self.display, WHITE, special_food_rect, 2) # Draw a white border around the special apple

            stem_width = BLOCK_SIZE // 5
            stem_height = BLOCK_SIZE // 4
            stem_x = self.special_food.x + (BLOCK_SIZE // 2) - (stem_width // 2)
            stem_y = self.special_food.y - stem_height + (BLOCK_SIZE // 10)
            stem_rect = pygame.Rect(stem_x, stem_y, stem_width, stem_height)
            pygame.draw.rect(self.display, DARK_GOLD_STEM_COLOR, stem_rect)

    def _update_snake(self, tail=None):
        # Erase the old tail by redrawing the background/grid over it
        if tail:
            bg_rect = pygame.Rect(tail.x, tail.y, BLOCK_SIZE, BLOCK_SIZE)
            pygame.draw.rect(self.display, BACKGROUND_COLOR, bg_rect)
            if tail.x % BLOCK_SIZE == 0:
                pygame.draw.line(
                    self.display,
                    GRID_COLOR,
                    (tail.x, tail.y),
                    (tail.x, tail.y + BLOCK_SIZE),
                )
            if tail.y % BLOCK_SIZE == 0:
                pygame.draw.line(
                    self.display,
                    GRID_COLOR,
                    (tail.x, tail.y),
                    (tail.x + BLOCK_SIZE, tail.y),
                )
            pygame.draw.line(
                self.display,
                GRID_COLOR,
                (tail.x, tail.y),
                (tail.x, tail.y + BLOCK_SIZE),
            )
            pygame.draw.line(
                self.display,
                GRID_COLOR,
                (tail.x, tail.y),
                (tail.x + BLOCK_SIZE, tail.y),
            )
            pygame.draw.line(
                self.display,
                GRID_COLOR,
                (tail.x + BLOCK_SIZE, tail.y),
                (tail.x + BLOCK_SIZE, tail.y + BLOCK_SIZE),
            )
            pygame.draw.line(
                self.display,
                GRID_COLOR,
                (tail.x, tail.y + BLOCK_SIZE),
                (tail.x + BLOCK_SIZE, tail.y + BLOCK_SIZE),
            )

        # Draw each segment of the snake
        for i, pt in enumerate(self.snake):
            rect = pygame.Rect(pt.x, pt.y, BLOCK_SIZE, BLOCK_SIZE)
            if i == 0: # Draw the snake head (the first segment)
                pygame.draw.rect(self.display, SNAKE_HEAD_COLOR, rect)
                pygame.draw.rect(self.display, SNAKE_BORDER_COLOR, rect, 3) # Draw a thicker border for the head

                # Draw eyes on the snake head based on its current direction
                eye_radius = BLOCK_SIZE // 6
                pupil_radius = BLOCK_SIZE // 10

                # Calculate eye positions based on direction to make them look forward
                if self.direction == Direction.RIGHT:
                    eye1_center = (pt.x + BLOCK_SIZE * 0.7, pt.y + BLOCK_SIZE * 0.3)
                    eye2_center = (pt.x + BLOCK_SIZE * 0.7, pt.y + BLOCK_SIZE * 0.7)
                elif self.direction == Direction.LEFT:
                    eye1_center = (pt.x + BLOCK_SIZE * 0.3, pt.y + BLOCK_SIZE * 0.3)
                    eye2_center = (pt.x + BLOCK_SIZE * 0.3, pt.y + BLOCK_SIZE * 0.7)
                elif self.direction == Direction.UP:
                    eye1_center = (pt.x + BLOCK_SIZE * 0.3, pt.y + BLOCK_SIZE * 0.3)
                    eye2_center = (pt.x + BLOCK_SIZE * 0.7, pt.y + BLOCK_SIZE * 0.3)
                elif self.direction == Direction.DOWN:
                    eye1_center = (pt.x + BLOCK_SIZE * 0.3, pt.y + BLOCK_SIZE * 0.7)
                    eye2_center = (pt.x + BLOCK_SIZE * 0.7, pt.y + BLOCK_SIZE * 0.7)

                # Draw the eyes (white circles)
                pygame.draw.circle(
                    self.display,
                    EYE_COLOR,
                    (int(eye1_center[0]), int(eye1_center[1])),
                    eye_radius,
                )
                pygame.draw.circle(
                    self.display,
                    EYE_COLOR,
                    (int(eye2_center[0]), int(eye2_center[1])),
                    eye_radius,
                )

                # Draw the pupils (black circles) slightly offset within the eyes (can be added for more detail)
                pygame.draw.circle(
                    self.display,
                    PUPIL_COLOR,
                    (int(eye1_center[0]), int(eye1_center[1])),
                    pupil_radius,
                )
                pygame.draw.circle(
                    self.display,
                    PUPIL_COLOR,
                    (int(eye2_center[0]), int(eye2_center[1])),
                    pupil_radius,
                )

            else: # Draw snake body segments (all segments after the head)
                pygame.draw.rect(self.display, SNAKE_BODY_COLOR, rect)
                pygame.draw.rect(self.display, SNAKE_HEAD_COLOR, rect, 1)

    def _update_score(self):
        # Clear the previous score display area by drawing a background-colored rectangle over it
        score_bg_rect = pygame.Rect(0, 0, 250, 50)
        pygame.draw.rect(self.display, BACKGROUND_COLOR, score_bg_rect)

        # Render the current score and level as text
        text_str = "Score: {}  Level: {}".format(self.score, self.level)
        text = font.render(text_str, True, WHITE)
        self.display.blit(text, [10, 5])

    # Update the full game display to show the latest drawing
    def _flip_display(self):
        pygame.display.flip()

    # Consolidated method to update all UI elements in the correct order
    def _update_ui(self):
        self._create_background() # Redraw the background and grid
        self._draw_obstacles() # Redraw obstacles on top of the background
        self._update_food() # Redraw regular food
        self._update_special_food() # Redraw special food (if present)
        self._update_snake() # Redraw the snake (head and body)
        self._update_score() # Redraw the score and level on top of everything else
        self._flip_display() # Update the entire display to show the changes

    def _move(self, action):
        clock_wise = [Direction.RIGHT, Direction.DOWN, Direction.LEFT, Direction.UP] # List of directions in clockwise order
        idx = clock_wise.index(self.direction) # Get the index of the current direction in the clockwise list

        # Determine the new direction based on the action
        if np.array_equal(action, [1, 0, 0]): # If action is straight
            new_dir = clock_wise[idx]
        elif np.array_equal(action, [0, 1, 0]): # If action is turn right
            next_idx = (idx + 1) % 4
            new_dir = clock_wise[next_idx]
        else: # If action is turn left
            next_idx = (idx - 1) % 4
            new_dir = clock_wise[next_idx]

        self.direction = new_dir # Update the snake's direction to the determined new direction

        # Calculate the new head position based on the updated direction and block size
        x = self.head.x
        y = self.head.y
        if self.direction == Direction.RIGHT:
            x += BLOCK_SIZE
        elif self.direction == Direction.LEFT:
            x -= BLOCK_SIZE
        elif self.direction == Direction.DOWN:
            y += BLOCK_SIZE
        elif self.direction == Direction.UP:
            y -= BLOCK_SIZE

        # Apply wrapping around the screen boundaries (toroidal grid)
        x = (x + self.w) % self.w
        y = (y + self.h) % self.h

        self.head = Point(x, y) # Update the snake's head position to the newly calculated coordinates
