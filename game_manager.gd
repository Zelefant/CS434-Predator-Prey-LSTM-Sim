extends Node

# References
@export var predator_node: CharacterBody2D
@export var prey_node:     CharacterBody2D
@export var tilemap:       TileMapLayer

# Round settings
@export var round_duration:  float    = 60.0
@export var catch_radius:    float    = 5.0
@export var tile_size:       int      = 8

# Spawn tiles
@export var predator_spawn_tile: Vector2i = Vector2i(1,  1)
@export var prey_spawn_tile:     Vector2i = Vector2i(14, 14)

# State machine
enum State {
	WAITING_FOR_CONNECTION,   # before Python connects at all
	WAITING_FOR_READY,        # Python connected; waiting for post-training "ready"
	RUNNING,                  # round in progress
}
var _state: State = State.WAITING_FOR_CONNECTION

# Round state
var _round_timer:  float = 0.0
var _round_number: int   = 0
var _prey_caught:  bool  = false

# Signals
signal round_started(round_num: int)
signal round_ended
signal prey_caught

func _ready() -> void:
	process_mode = Node.PROCESS_MODE_ALWAYS

	get_tree().paused = true
	print("[GameManager] Paused, waiting for Python to connect.")

	if prey_node:
		prey_node.connect("python_connected", _on_python_connected)
		prey_node.connect("python_ready", _on_python_ready)

		if prey_node.has_method("is_python_connected") and prey_node.is_python_connected():
			_on_python_connected()


func _process(delta: float) -> void:
	if _state != State.RUNNING:
		return

	if not _prey_caught:
		var dist: float = predator_node.global_position.distance_to(
			prey_node.global_position
		)
		if dist <= catch_radius:
			_trigger_prey_caught()
			return

	_round_timer -= delta
	if _round_timer <= 0.0:
		_trigger_round_end()


func _on_python_connected() -> void:
	print("[GameManager] Python connected. Waiting for first 'ready' signal …")
	_state = State.WAITING_FOR_READY


func _on_python_ready() -> void:
	if _state == State.WAITING_FOR_CONNECTION:
		print("[GameManager] Got ready before connection state update, accepting it.")
		_state = State.WAITING_FOR_READY

	if _state != State.WAITING_FOR_READY:
		push_warning("[GameManager] Got python_ready in unexpected state: %s" % str(_state))
		return

	_start_round()


func _start_round() -> void:
	_round_number += 1
	_round_timer   = round_duration
	_prey_caught   = false
	_state         = State.RUNNING

	# Reset entity positions and internal state
	_spawn_at_tile(predator_node, predator_spawn_tile)
	_spawn_at_tile(prey_node, prey_spawn_tile)

	if predator_node.has_method("reset_for_round"):
		predator_node.reset_for_round(predator_spawn_tile)

	emit_signal("round_started", _round_number)

	# Let entities know a new round began so that they can reset states
	emit_signal("round_started", _round_number)

	# entities can move again
	get_tree().paused = false
	print("[GameManager] Round %d started." % _round_number)


func _trigger_prey_caught() -> void:
	_prey_caught = true
	_state       = State.WAITING_FOR_READY

	# Pause immediately so nothing moves while lstm trains
	get_tree().paused = true

	print("[GameManager] Prey caught in round %d! Pausing for training …" % _round_number)
	emit_signal("prey_caught")


func _trigger_round_end() -> void:
	_state = State.WAITING_FOR_READY
	get_tree().paused = true

	print("[GameManager] Round %d ended – prey survived! Pausing for training …" % _round_number)
	emit_signal("round_ended")


# helper stuff
#----------------------
func _spawn_at_tile(entity: CharacterBody2D, tile: Vector2i) -> void:
	entity.global_position = tilemap.to_global(tilemap.map_to_local(tile))


func get_round_time_remaining() -> float:
	return max(_round_timer, 0.0)


func get_round_number() -> int:
	return _round_number
