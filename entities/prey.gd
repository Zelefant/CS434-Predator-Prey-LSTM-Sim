extends CharacterBody2D

# References 
@export var tilemap:      TileMapLayer
@export var predator_node: CharacterBody2D
@export var game_manager:  Node

# Movement 
@export var speed:     float = 30.0
@export var tile_size: int   = 8

# Socket config 
@export var python_host: String = "127.0.0.1"
@export var python_port: int    = 5000

# Wall detection 
@export var wall_source_id:     int        = 0
@export var wall_atlas_coords:  Vector2i   = Vector2i(0, 0)

# Socket internals 
var _socket:      StreamPeerTCP = StreamPeerTCP.new()
var _connected:   bool          = false
var _recv_buffer: String        = ""

# Movement internals 
var _current_dir: Vector2 = Vector2.ZERO
var _queued_dir:  Vector2 = Vector2.ZERO
var _target_pos:  Vector2 = Vector2.ZERO
var _moving:      bool    = false

# Round state 
var _alive:              bool = true
var _step_count:         int  = 0
var _waiting_for_ready:  bool = false
var _connecting:         bool = false
var last_step_dist:		 float = -1.0

const DIRS: Array[Vector2i] = [
	Vector2i( 1,  0),
	Vector2i(-1,  0),
	Vector2i( 0,  1),
	Vector2i( 0, -1),
]

const DIR_MAP: Dictionary = {
	"UP":    Vector2( 0, -1),
	"DOWN":  Vector2( 0,  1),
	"LEFT":  Vector2(-1,  0),
	"RIGHT": Vector2( 1,  0),
	"NONE":  Vector2.ZERO,
}


signal python_connected
signal python_ready
signal step_completed(observation: Dictionary, reward: float, done: bool)


func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS

	_snap_to_grid()
	_target_pos = global_position

	# Listen for round events from GameManager
	if game_manager:
		game_manager.connect("round_started", _on_round_started)
		game_manager.connect("round_ended",   _on_round_ended)
		game_manager.connect("prey_caught",   _on_prey_caught)

	_attempt_connect()


func _physics_process(delta: float) -> void:
	_poll_socket()

	# Do not run gameplay logic while paused/waiting/dead
	if get_tree().paused:
		return

	if not _alive or _waiting_for_ready:
		return

	if _moving:
		_slide_toward_target(delta)
	else:
		_complete_step()


func _attempt_connect() -> void:
	if _connecting:
		return
	_connecting = true
	var err: int = _socket.connect_to_host(python_host, python_port)
	if err == OK:
		print("[Prey] Connecting to Python at %s:%d …" % [python_host, python_port])
	else:
		push_warning("[Prey] connect_to_host error %d – retrying in 2 s." % err)
		_connecting = false
		await get_tree().create_timer(2.0).timeout
		_attempt_connect()


func _poll_socket() -> void:
	_socket.poll()
	
	if not _connected:
		var status: int = _socket.get_status()
		match status:
			StreamPeerTCP.STATUS_CONNECTED:
				_connected  = true
				_connecting = false
				print("[Prey] Connected to Python controller.")
				emit_signal("python_connected")
			StreamPeerTCP.STATUS_ERROR, StreamPeerTCP.STATUS_NONE:
				if _connecting:
					return   # still mid-connect, give it time
				_connected  = false
				_connecting = false
				push_warning("[Prey] Socket error – reconnecting in 2 s.")
				await get_tree().create_timer(2.0).timeout
				_socket = StreamPeerTCP.new()
				_attempt_connect()
				return
			_:
				return

	# Read available bytes
	var available: int = _socket.get_available_bytes()
	if available > 0:
		var raw: String = _socket.get_string(available)
		_recv_buffer   += raw
		_parse_incoming()


func _parse_incoming() -> void:
	while "\n" in _recv_buffer:
		var idx: int    = _recv_buffer.find("\n")
		var line: String = _recv_buffer.substr(0, idx).strip_edges()
		_recv_buffer     = _recv_buffer.substr(idx + 1)

		if line.is_empty():
			continue

		var json      := JSON.new()
		var parse_err: int = json.parse(line)
		if parse_err != OK:
			push_warning("[Prey] Bad JSON from Python: " + line)
			continue

		_handle_message(json.get_data())


func _handle_message(msg: Dictionary) -> void:
	if msg.get("ready", false):
		print("[Prey] Python is ready – signalling GameManager.")
		_waiting_for_ready = false
		emit_signal("python_ready")
		return

	# Action
	if msg.has("action"):
		var action: String = str(msg["action"]).to_upper()
		if DIR_MAP.has(action):
			_queued_dir = DIR_MAP[action]
		else:
			push_warning("[Prey] Unknown action: " + action)


func _complete_step() -> void:
	_step_count += 1
	var obs:    Dictionary = _build_observation()
	var reward: float      = _compute_reward(0.0)
	var done:   bool       = false

	emit_signal("step_completed", obs, reward, done)
	_send_step_data(obs, reward, done)

	if _queued_dir != Vector2.ZERO:
		_apply_queued_direction()


func _apply_queued_direction() -> void:
	var desired:      Vector2   = _queued_dir
	_queued_dir                 = Vector2.ZERO

	var current_tile: Vector2i  = _world_to_tile(global_position)
	var next_tile:    Vector2i  = current_tile + Vector2i(desired)

	if not _is_wall(next_tile):
		_current_dir = desired
	_begin_move()


func _compute_reward(terminal_bonus: float) -> float:
	var p: float = global_position.distance_to(predator_node.global_position)
	p = max(p, 0.01)

	var delta_p: float = 0.0
	if last_step_dist != -1.0:
		delta_p = p - last_step_dist

	var r: float = 0.001 * p + 0.1 * delta_p + 0.02 + terminal_bonus
	r = clamp(r, -15.0, 15.0)

	last_step_dist = p
	return r


func _build_observation() -> Dictionary:
	var prey_tile: Vector2i = _world_to_tile(global_position)
	var pred_tile: Vector2i = _world_to_tile(predator_node.global_position)

	var walls: Dictionary = {}
	for d in DIRS:
		walls[_dir_label(Vector2(d))] = _is_wall(prey_tile + d)

	return {
		"prey_tile":     [prey_tile.x, prey_tile.y],
		"predator_tile": [pred_tile.x, pred_tile.y],
		"prey_pos":      [global_position.x, global_position.y],
		"predator_pos":  [predator_node.global_position.x, predator_node.global_position.y],
		"distance":      global_position.distance_to(predator_node.global_position),
		"walls":         walls,
		"step":          _step_count,
	}


func _dir_label(d: Vector2) -> String:
	if d == Vector2( 0, -1): return "UP"
	if d == Vector2( 0,  1): return "DOWN"
	if d == Vector2(-1,  0): return "LEFT"
	if d == Vector2( 1,  0): return "RIGHT"
	return "NONE"


func _send_step_data(obs: Dictionary, reward: float, done: bool) -> void:
	if not _connected:
		return
	var payload: String = JSON.stringify({
		"observation": obs,
		"reward":      reward,
		"done":        done,
	}) + "\n"
	_socket.put_data(payload.to_utf8_buffer())


func _on_round_started(_round_num: int) -> void:
	_alive      = true
	_step_count = 0
	_moving     = false
	_current_dir = Vector2.ZERO
	_queued_dir  = Vector2.ZERO
	_snap_to_grid()
	_target_pos = global_position
	last_step_dist = -1.0


func _on_prey_caught() -> void:
	_alive             = false
	_waiting_for_ready = true

	var obs:    Dictionary = _build_observation()
	var reward: float      = _compute_reward(-15.0)
	emit_signal("step_completed", obs, reward, true)
	_send_step_data(obs, reward, true)
	print("[Prey] Caught! Terminal reward %.2f sent. Waiting for Python to train …" % reward)


func _on_round_ended() -> void:
	if not _alive:
		return
	_waiting_for_ready = true

	var obs:    Dictionary = _build_observation()
	var reward: float      = _compute_reward(15.0)
	emit_signal("step_completed", obs, reward, true)
	_send_step_data(obs, reward, true)
	print("[Prey] Survived! Terminal reward %.2f sent. Waiting for Python to train …" % reward)


func _begin_move() -> void:
	var current_tile: Vector2i = _world_to_tile(global_position)
	var next_tile:    Vector2i = current_tile + Vector2i(_current_dir)

	if _is_wall(next_tile) or _current_dir == Vector2.ZERO:
		_moving = false 
		return

	_target_pos = _tile_to_world(next_tile)
	_moving     = true


func _slide_toward_target(delta: float) -> void:
	var to_target:      Vector2 = _target_pos - global_position
	var dist_remaining: float   = to_target.length()
	var step:           float   = speed * delta

	if step >= dist_remaining:
		global_position = _target_pos
		_moving         = false
	else:
		global_position += to_target.normalized() * step


# helper stuff
# -------------------------------
func _snap_to_grid() -> void:
	global_position = _tile_to_world(_world_to_tile(global_position))


func _world_to_tile(world_pos: Vector2) -> Vector2i:
	return tilemap.local_to_map(tilemap.to_local(world_pos))


func _tile_to_world(tile: Vector2i) -> Vector2:
	return tilemap.to_global(tilemap.map_to_local(tile))


func _is_wall(tile: Vector2i) -> bool:
	var data: TileData = tilemap.get_cell_tile_data(tile)
	if data == null:
		return true
	return (
		tilemap.get_cell_source_id(tile)    == wall_source_id and
		tilemap.get_cell_atlas_coords(tile) == wall_atlas_coords
	)
	
func is_python_connected() -> bool:
	return _connected
