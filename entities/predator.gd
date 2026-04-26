extends CharacterBody2D

# References
@export var tilemap: TileMapLayer
@export var prey_node: CharacterBody2D

# Speed & grid
@export var speed: float = 90.0
@export var tile_size: int = 8
@export var maze_origin_tile: Vector2i = Vector2i(0, 0)
@export var maze_size_tiles: Vector2i = Vector2i(16, 16)

# Vision
@export var sight_range: float = 300.0
@export var sight_fov_deg: float = 90.0

# Smell
@export var smell_update_interval: float = 1.5   # seconds

# State machine
enum State { SEARCH, CHASE }
var _state: State = State.SEARCH

# Internal movement
var _current_dir: Vector2 = Vector2.RIGHT
var _current_tile_dir: Vector2i = Vector2i.RIGHT
var _target_pos: Vector2 = Vector2.ZERO
var _moving: bool = false

# Smell brain
var _smell_quadrant: Vector2 = Vector2.ZERO
var _smell_timer: float = 0.0

# Search state 
var _search_target: Vector2 = Vector2.ZERO  # world pos to go to
var _search_path: Array[Vector2i] = []
var _search_path_index: int = 0

# Tile directions 
const DIRS: Array[Vector2i] = [
	Vector2i(1, 0), Vector2i(-1, 0),
	Vector2i(0, 1), Vector2i(0, -1)
]

# Wall tile source/atlas
@export var wall_source_id: int = 0
@export var wall_atlas_coords: Vector2i = Vector2i(0, 0)   # red wall tile


func _ready() -> void:
	_snap_to_grid()
	_target_pos = global_position
	_update_smell()


func _physics_process(delta: float) -> void:
	if get_tree().paused:
		return
		
	# Update smell brain
	_smell_timer -= delta
	if _smell_timer <= 0.0:
		_update_smell()
		_smell_timer = smell_update_interval

	# Check line of sight
	var has_los: bool = _has_line_of_sight()
	if has_los:
		_state = State.CHASE
	else:
		if _state == State.CHASE:
			_state = State.SEARCH
			_search_target = _smell_quadrant
			_plan_search_path()

	# move
	if _moving:
		_slide_toward_target(delta)
	else:
		match _state:
			State.CHASE:  _choose_chase_direction()
			State.SEARCH: _choose_search_direction()
		_begin_move()


func _update_smell() -> void:
	if prey_node == null:
		return

	var prey_tile: Vector2i = _world_to_tile(prey_node.global_position)

	var local_prey: Vector2i = prey_tile - maze_origin_tile

	var half_x: int = maze_size_tiles.x / 2
	var half_y: int = maze_size_tiles.y / 2

	var qx: int = 1 if local_prey.x >= half_x else -1
	var qy: int = 1 if local_prey.y >= half_y else -1

	var center_x: int = maze_origin_tile.x + half_x + qx * (half_x / 2)
	var center_y: int = maze_origin_tile.y + half_y + qy * (half_y / 2)

	var new_smell_quadrant: Vector2 = _tile_to_world(Vector2i(center_x, center_y))

	print(
	"[Smell] prey_tile=", prey_tile,
	" local_prey=", local_prey,
	" smell_tile=", Vector2i(center_x, center_y),
	" is_wall=", _is_wall(Vector2i(center_x, center_y))
	)

	if new_smell_quadrant != _smell_quadrant:
		_smell_quadrant = new_smell_quadrant

		if _state == State.SEARCH:
			var target_tile: Vector2i = _pick_random_tile_in_smell_quadrant()
			_search_target = _tile_to_world(target_tile)
			print("[Smell Target] random target_tile=", target_tile, " is_wall=", _is_wall(target_tile))
			_plan_search_path()
		


func _has_line_of_sight() -> bool:
	if prey_node == null:
		return false

	var to_prey: Vector2 = prey_node.global_position - global_position
	var dist: float      = to_prey.length()

	if dist > sight_range:
		return false

	# Field-of-view cone check
	var angle_to_prey: float = rad_to_deg(to_prey.angle())
	var facing_angle: float  = rad_to_deg(_current_dir.angle())
	var delta_angle: float   = abs(wrapf(angle_to_prey - facing_angle, -180.0, 180.0))
	if delta_angle > sight_fov_deg:
		return false

	# Raycast for wall
	var space := get_world_2d().direct_space_state
	var query  := PhysicsRayQueryParameters2D.create(
		global_position,
		prey_node.global_position
	)
	query.exclude = [self]
	var result := space.intersect_ray(query)
	if result and result["collider"] != prey_node:
		return false

	return true


func _choose_chase_direction() -> void:
	var best_dir: Vector2i = Vector2i(_current_dir)
	var best_dist: float   = INF
	var current_tile: Vector2i = _world_to_tile(global_position)

	for d in DIRS:
		if d == -_current_tile_dir:
			continue		
		var next_tile: Vector2i = current_tile + d
		if _is_wall(next_tile):
			continue
		var next_world: Vector2 = _tile_to_world(next_tile)
		var dist: float = next_world.distance_to(prey_node.global_position)
		if dist < best_dist:
			best_dist = dist
			best_dir  = d

	_current_tile_dir = best_dir
	_current_dir = Vector2(best_dir)



func _choose_search_direction() -> void:
	if _search_path.is_empty() or _search_path_index >= _search_path.size():
		var target_tile: Vector2i = _pick_random_tile_in_smell_quadrant()
		_search_target = _tile_to_world(target_tile)
		_plan_search_path()
		return

	var next_tile: Vector2i = _search_path[_search_path_index]
	var desired_dir: Vector2i = next_tile - _world_to_tile(global_position)

	if desired_dir == -_current_tile_dir:
		_choose_non_reverse_open_direction()
		_search_path.clear()
		_search_path_index = 0
		return

	if not _is_wall(next_tile):
		_current_tile_dir = desired_dir
		_current_dir = Vector2(desired_dir)
		_search_path_index += 1

func _pick_random_tile_in_smell_quadrant() -> Vector2i:
	var smell_tile: Vector2i = _world_to_tile(_smell_quadrant)

	var half_x: int = maze_size_tiles.x / 2
	var half_y: int = maze_size_tiles.y / 2
	var quadrant_w: int = half_x
	var quadrant_h: int = half_y

	var local_smell: Vector2i = smell_tile - maze_origin_tile

	var quadrant_origin_x: int = maze_origin_tile.x
	if local_smell.x >= half_x:
		quadrant_origin_x += half_x

	var quadrant_origin_y: int = maze_origin_tile.y
	if local_smell.y >= half_y:
		quadrant_origin_y += half_y

	for i in range(5):
		var candidate: Vector2i = Vector2i(
			randi_range(quadrant_origin_x, quadrant_origin_x + quadrant_w - 1),
			randi_range(quadrant_origin_y, quadrant_origin_y + quadrant_h - 1)
		)

		if not _is_wall(candidate):
			return candidate

	return Vector2i(
		randi_range(quadrant_origin_x, quadrant_origin_x + quadrant_w - 1),
		randi_range(quadrant_origin_y, quadrant_origin_y + quadrant_h - 1)
	)

func _choose_non_reverse_open_direction() -> void:
	var current_tile: Vector2i = _world_to_tile(global_position)

	for d in DIRS:
		if d == -_current_tile_dir:
			continue

		var candidate: Vector2i = current_tile + d
		if not _is_wall(candidate):
			_current_tile_dir = d
			_current_dir = Vector2(d)
			return

func _plan_search_path() -> void:
	_search_path.clear()
	_search_path_index = 0

	var start: Vector2i = _world_to_tile(global_position)
	var goal: Vector2i  = _world_to_tile(_search_target)

	# BFS
	var queue: Array[Vector2i] = [start]
	var visited: Dictionary     = { start: true }
	var parent: Dictionary      = {}

	while not queue.is_empty():
		var cur: Vector2i = queue.pop_front()
		if cur == goal:
			var path: Array[Vector2i] = []
			var node: Vector2i = cur
			while node != start:
				path.push_front(node)
				node = parent[node]
			_search_path = path
			return
		for d in DIRS:
			var nb: Vector2i = cur + d
			if not visited.has(nb) and not _is_wall(nb):
				visited[nb] = true
				parent[nb]  = cur
				queue.append(nb)

	# No path found, just stay put for now
	_search_path = []


func _begin_move() -> void:
	var current_tile: Vector2i = _world_to_tile(global_position)
	var next_tile: Vector2i    = current_tile + Vector2i(_current_dir)

	if _is_wall(next_tile):
		for d in DIRS:
			if d == -_current_tile_dir:
				continue
			var candidate: Vector2i = current_tile + d
			if not _is_wall(candidate):
				_current_tile_dir = d
				_current_dir = Vector2(d)
				next_tile    = candidate
				break

	_target_pos = _tile_to_world(next_tile)
	_moving     = true


func _slide_toward_target(delta: float) -> void:
	var dir_to_target: Vector2 = (_target_pos - global_position)
	var dist_remaining: float  = dir_to_target.length()
	var step: float            = speed * delta

	if step >= dist_remaining:
		global_position = _target_pos
		_moving         = false
	else:
		global_position += dir_to_target.normalized() * step

# helper stuff
# --------------
func _snap_to_grid() -> void:
	var tile: Vector2i = _world_to_tile(global_position)
	global_position    = _tile_to_world(tile)


func _world_to_tile(world_pos: Vector2) -> Vector2i:
	return tilemap.local_to_map(tilemap.to_local(world_pos))


func _tile_to_world(tile: Vector2i) -> Vector2:
	return tilemap.to_global(tilemap.map_to_local(tile))


func _is_wall(tile: Vector2i) -> bool:
	var data: TileData = tilemap.get_cell_tile_data(tile)
	if data == null:
		return true
	var source_id: int     = tilemap.get_cell_source_id(tile)
	var atlas_coords: Vector2i = tilemap.get_cell_atlas_coords(tile)
	return source_id == wall_source_id and atlas_coords == wall_atlas_coords

func reset_for_round(spawn_tile: Vector2i) -> void:
	global_position = _tile_to_world(spawn_tile)

	_state = State.SEARCH
	_current_tile_dir = Vector2i.RIGHT
	_current_dir = Vector2(_current_tile_dir)
	_target_pos = global_position
	_moving = false

	_smell_timer = 0.0
	_update_smell()

	var target_tile: Vector2i = _pick_random_tile_in_smell_quadrant()
	_search_target = _tile_to_world(target_tile)
	print("[Reset Target] random target_tile=", target_tile, " is_wall=", _is_wall(target_tile))
	_search_path.clear()
	_search_path_index = 0
	_plan_search_path()
