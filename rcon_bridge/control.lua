-- control.lua: the RCON bridge mod. Every slash command here is what Python's rcon_bridge.py calls.
-- Replies go back through rcon.print ("OK: ..." / "ERROR: ..." or JSON), game.print only shows up in game.
-- The AI plays as force "AI" with its own character; nothing here needs a real player to be online.
local json = require("json")

-- Item count of one inventory (0 if the entity doesn't have it)
local function inv_count(inv)
    if inv and inv.valid then return inv.get_item_count() end
    return 0
end

-- Name of the first item in an inventory (furnace source is a single slot, so this is "what is smelting")
local function inv_first_item(inv)
    if inv and inv.valid and not inv.is_empty() then
        for i = 1, #inv do
            local stack = inv[i]
            if stack.valid_for_read then return stack.name end
        end
    end
    return nil
end

-- What is inside a machine: lets Python mask take/insert and gives the GNN fuel/input/output state.
--   fuel_count   : items in the fuel slot (burner entities)
--   fuel_item    : which fuel is in it (a burner fuel slot holds one item type)
--   input_count  : items waiting to be processed (furnace source / assembler input / lab input)
--   input_item   : item in the furnace source slot (furnaces only accept one item type at a time)
--   input_items  : {item = count} of an assembler's ingredients (which one has run out, for stage 4's next missing item)
--   output_count : finished items ready to be taken (furnace result / assembler output)
local function add_inventory_info(entity, entity_data)
    local fuel_ok, fuel = pcall(function() return entity.get_fuel_inventory() end)
    if fuel_ok and fuel then
        entity_data.fuel_count = inv_count(fuel)
        entity_data.fuel_item = inv_first_item(fuel)
    end
    if entity.type == "furnace" then
        local src = entity.get_inventory(defines.inventory.furnace_source)
        entity_data.input_count = inv_count(src)
        entity_data.input_item = inv_first_item(src)
        entity_data.output_count = inv_count(entity.get_inventory(defines.inventory.furnace_result))
    elseif entity.type == "assembling-machine" then
        local input = entity.get_inventory(defines.inventory.assembling_machine_input)
        entity_data.input_count = inv_count(input)
        if input and input.valid and not input.is_empty() then
            entity_data.input_items = {}
            for i = 1, #input do
                local stack = input[i]
                if stack.valid_for_read then
                    entity_data.input_items[stack.name] = (entity_data.input_items[stack.name] or 0) + stack.count
                end
            end
        end
        entity_data.output_count = inv_count(entity.get_inventory(defines.inventory.assembling_machine_output))
    elseif entity.type == "lab" then
        entity_data.input_count = inv_count(entity.get_inventory(defines.inventory.lab_input))
    elseif entity.type == "container" then
        local inside = entity.get_inventory(defines.inventory.chest)
        entity_data.output_count = inv_count(inside)
        entity_data.output_item = inv_first_item(inside)
    end
end

-- His chests, added to a scan's list. Only his own ones: a map can have chests that nobody built (the crashed ship)
local function add_his_chests(surface, radius, entities)
    for _, chest in pairs(surface.find_entities_filtered{position = {0, 0}, radius = radius, name = "wooden-chest", force = "AI"}) do
        entities[#entities + 1] = chest
    end
end

local function scan_entities()
    local entities_list = {}
    local surface = game.surfaces[1]

    -- Every building type the env knows (add a type here to make it show up in the graph).
    -- A fixed circle around the spawn: plenty on our 50x50 maps, but bigger maps would need a bigger radius
	local entities = surface.find_entities_filtered{
		position = {0, 0},
		radius = 128,
		type = {
			"assembling-machine",
			"furnace",
			"mining-drill",
			"transport-belt",
			"underground-belt",
			"chemical-plant",
			"inserter",
			"boiler",
			"generator",
			"oil-refinery",
			"lab",
			"offshore-pump",
			"pipe",
			"pipe-to-ground",
			"electric-pole",
            "splitter",
            "pump",
            "electric-energy-interface"  -- stage 3's power source (/power_tier)
		}
	}
    add_his_chests(surface, 128, entities)

    for _, entity in pairs(entities) do
        local entity_data = {}

        -- For everything: name and position. The rest depends on what the entity can report
        entity_data.machine_name = entity.name
        entity_data.x = entity.position.x
        entity_data.y = entity.position.y

        if entity.name == "assembling-machine-1" then
			entity_data.status = entity.status or 0 --active state
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
        end

		if entity.name == "oil-refinery" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
		end

		if entity.name == "chemical-plant" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
		end

        if entity.type == "furnace" then
			entity_data.status = entity.status or 0 --active state
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
        end

        if entity.type == "mining-drill" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
        end

		if entity.type == "transport-belt" then
			entity_data.rotation = entity.direction or "None" --rotation
		end

		if entity.type == "underground-belt" then
			entity_data.rotation = entity.direction or "None" --rotation
		end

		if entity.type == "inserter" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
		end

		if entity.name == "boiler" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
		end

		if entity.name == "steam-engine" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
		end

		if entity.name == "lab" then
			entity_data.status = entity.status or 0 --active state
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
		end

		if entity.name == "offshore-pump" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
		end

		if entity.name == "pipe" then
		end

		if entity.name == "pipe-to-ground" then
			entity_data.rotation = entity.direction or "None" --rotation
		end

		if entity.type == "electric-pole" then
		end

        if entity.type == "pump" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
		end

        add_inventory_info(entity, entity_data)

        table.insert(entities_list, entity_data)
    end

    return json.encode(entities_list)
end


local function scan_ore()
    local resources_list = {}
    local surface = game.surfaces[1]

    local entities = surface.find_entities_filtered{
        position = {0, 0},
        type = {"resource", "tree"},
        radius = 250
    }

    for _, entity in pairs(entities) do

        if entity.type == "tree" or
           entity.name == "iron-ore" or
           entity.name == "copper-ore" or
           entity.name == "coal" or
           entity.name == "crude-oil" or
           entity.name == "stone" then

            local entity_data = {
                name = entity.name,
                type = entity.type,
                x = entity.position.x,
                y = entity.position.y
            }

            table.insert(resources_list, entity_data)
        end
    end

    return json.encode(resources_list)
end

local function scan_entities_boundingboxes()
	local entities_list = {}
    local surface = game.surfaces[1]

    -- Same types as scan_entities, with selection boxes for Edging.py (radius: the whole map)
	local entities = surface.find_entities_filtered{
		position = {0, 0},
		radius = 10000,
		type = {
			"assembling-machine",
			"furnace",
			"mining-drill",
			"transport-belt",
			"underground-belt",
			"chemical-plant",
			"inserter",
			"boiler",
			"generator",
			"oil-refinery",
			"lab",
			"offshore-pump",
			"pipe",
			"pipe-to-ground",
			"electric-pole",
            "splitter",
            "pump",
            "electric-energy-interface"  -- stage 3's power source (/power_tier)
		}
	}
	add_his_chests(surface, 10000, entities)

	for _, entity in pairs(entities) do
        local entity_data = {}

		entity_data.machine_name = entity.name
        entity_data.x = entity.position.x
        entity_data.y = entity.position.y
		entity_data.selection_box = entity.selection_box
		entity_data.rotation = entity.direction or "None"

		table.insert(entities_list, entity_data)
	end
	return json.encode(entities_list)
end

local function scan_resources()
    local resources_list = {}
    local surface = game.surfaces[1]


    local resources = surface.find_entities_filtered{
        position = {0, 0},
        type = "resource",
        radius = 500
    }

    for _, resource in pairs(resources) do

        if resource.name == "iron-ore" or
           resource.name == "copper-ore" or
           resource.name == "coal" or
           resource.name == "crude-oil" or
           resource.name == "stone" then


            local resource_data = {
                name = resource.name,
                x = resource.position.x,
                y = resource.position.y
            }

            table.insert(resources_list, resource_data)
        end
    end

    return json.encode(resources_list)
end

local function scan_research()
    local research_list = {}
    local force = game.forces["AI"]

    -- Only what's done: the unlocked items follow from these (mappings.get_available_items)
    for name, technology in pairs(force.technologies) do
        if technology.researched then
            local tech_data = {
                name = name,
                researched = true
            }
            table.insert(research_list, tech_data)
        end
    end

    return json.encode(research_list)
end

commands.add_command("scan_entities", "Returns JSON list of assemblers", function(event)
    local json_str = scan_entities()
    if event.player_index == nil then
        rcon.print(json_str)
    else
        game.players[event.player_index].print(json_str)
    end
end)


commands.add_command("scan_entities_boundingboxes", "Returns JSON list of assemblers", function(event)
    local json_str = scan_entities_boundingboxes()
    if event.player_index == nil then
        rcon.print(json_str)
    else
        game.players[event.player_index].print(json_str)
    end
end)

commands.add_command("scan_research", "You get everything Researched | I get nothing", function(event)
    local json_str = scan_research()
    if event.player_index == nil then
        rcon.print(json_str)
    else
        game.players[event.player_index].print(json_str)
    end
end)
commands.add_command("scan_ore", "Returns JSON list of ores", function(event)
    local json_str = scan_ore()
    if event.player_index == nil then
        rcon.print(json_str)
    else
        game.players[event.player_index].print(json_str)
    end
end)

-- ============================================================
-- Actions, research and the episode reset
-- ============================================================

ai_research_index = 1

local AI_START_TECHS = {
    ["steam-power"] = true,
    ["electronics"] = true,
    ["automation-science-pack"] = true
}

local AI_RESEARCH_QUEUE = {
    "automation",
    "electric-mining-drill",
    "logistics",
    "logistic-science-pack",
    "fast-inserter",
    "steel-processing",
    "engine",
    "automation-2",
    "fluid-handling",
    "oil-gathering",
    "oil-processing",
    "plastics",
    "advanced-circuit"
}


local buildings = {
  "wooden-chest",  -- (was the storage tank, see mappings.py)
  "transport-belt",
  "fast-transport-belt",
  "underground-belt",
  "fast-underground-belt",
  "splitter",
  "fast-splitter",
  "burner-inserter",
  "inserter",
  "long-handed-inserter",
  "fast-inserter",
  "bulk-inserter",
  "small-electric-pole",
  "medium-electric-pole",
  "big-electric-pole",
  "pipe",
  "pipe-to-ground",
  "boiler",
  "steam-engine",
  "burner-mining-drill",
  "electric-mining-drill",
  "offshore-pump",
  "pumpjack",
  "stone-furnace",
  "steel-furnace",
  "assembling-machine-1",
  "assembling-machine-2",
  "oil-refinery",
  "chemical-plant",
  "lab"
}

-- Item-Liste
local item_list = {
    [0] = "none",
    [1] = "wooden-chest",
    [2] = "transport-belt",
    [3] = "fast-transport-belt",
    [4] = "underground-belt",
    [5] = "fast-underground-belt",
    [6] = "splitter",
    [7] = "fast-splitter",
    [8] = "burner-inserter",
    [9] = "inserter",
    [10] = "long-handed-inserter",
    [11] = "fast-inserter",
    [12] = "bulk-inserter",
    [13] = "small-electric-pole",
    [14] = "medium-electric-pole",
    [15] = "big-electric-pole",
    [16] = "pipe",
    [17] = "pipe-to-ground",
    [18] = "boiler",
    [19] = "steam-engine",
    [20] = "burner-mining-drill",
    [21] = "electric-mining-drill",
    [22] = "offshore-pump",
    [23] = "pumpjack",
    [24] = "stone-furnace",
    [25] = "steel-furnace",
    [26] = "assembling-machine-1",
    [27] = "assembling-machine-2",
    [28] = "oil-refinery",
    [29] = "chemical-plant",
    [30] = "lab",
    [31] = "iron-plate",
    [32] = "copper-plate",
    [33] = "steel-plate",
    [34] = "plastic-bar",
    [35] = "sulfur",
    [36] = "iron-gear-wheel",
    [37] = "iron-stick",
    [38] = "copper-cable",
    [39] = "electronic-circuit",
    [40] = "advanced-circuit",
    [41] = "engine-unit",
    [42] = "automation-science-pack",
    [43] = "logistic-science-pack",
    [44] = "chemical-science-pack",
    [45] = "wood",
    [46] = "coal",
    [47] = "stone",
    [48] = "iron-ore",
    [49] = "copper-ore",
    [50] = "stone-brick",
    [51] = "basic-oil-processing",
    [52] = "electric-energy-interface"  -- stage 3's power source, see /power_tier (a building too, below)
}
buildings[52] = "electric-energy-interface"

local recipe_exclude = {
    [46] = true,  -- wood
    [49] = true,  -- iron-ore
    [50] = true,  -- copper-ore
    [47] = true,  -- coal
    [48] = true,  -- stone
    -- (add any other item id here that isn't a recipe)
}

-- Raw resources can't be hand crafted
local craft_exclude = {
    [0] = true,  -- none
    [46] = true,  -- wood
    [49] = true,  -- iron-ore
    [50] = true,  -- copper-ore
    [47] = true,  -- coal
    [48] = true,  -- stone
}

local insert_exclude = {
    [52] = true,  -- basic-oil-processing
}


-- Pick HIS building on a tile, skipping ore, trees, rocks, stumps, items on the ground and characters.
-- Only force "AI" counts: everything he builds is his, the map's own stuff is neutral. Before Dec 2026 a tree stump
-- (type "corpse", left behind when he chops a tree) on the same tile as a furnace could win, and /take or
-- /insert_into hit the stump instead. Nothing changes after such a failure, so a greedy policy sent the same action
-- again: 1056 failed takes ("No items found in tree-stump") in one eval of run 20261216_024615_linux >_<
local NON_MACHINE_TYPES = {["resource"]=true, ["tree"]=true, ["simple-entity"]=true, ["corpse"]=true,
                           ["item-entity"]=true, ["character"]=true, ["character-corpse"]=true}
local function pick_machine(entities)
    for _, e in pairs(entities) do
        if e.valid and not NON_MACHINE_TYPES[e.type] and e.force and e.force.name == "AI" then return e end
    end
    return nil
end

-- Build something and remove it out of the character's inventory
-- /build x y <index(1-31)> <direction(0-3)>
commands.add_command("build", "", function(event)
  local surface = game.surfaces[1]

  local params = {}
  for param in string.gmatch(event.parameter or "", "%S+") do
    table.insert(params, param)
  end

  local x = tonumber(params[1])
  local y = tonumber(params[2])
  local index = tonumber(params[3])
  local dir_input = tonumber(params[4]) or 0

  local direction_map = {
    [0] = 0, [1] = 4, [2] = 8, [3] = 12
  }
  local direction = direction_map[dir_input] or 0
  local building = buildings[index]

  -- CASE 1: Invalid Index
  if not building then
    rcon.print("ERROR: Invalid building index!")
    return
  end

  local characters = surface.find_entities_filtered{name = "character", force = "AI"}
  local character = characters[1]

  -- CASE 2: No Character
  if not character then
    rcon.print("ERROR: No AI character found")
    return
  end

  local item_count = character.get_item_count(building)

  -- CASE 3: No Inventory
  if item_count < 1 then
    rcon.print("ERROR: Character has no " .. building .. " in inventory")
    return
  end

  local pos = {x, y}

  if surface.can_place_entity{name = building, position = pos, force = "AI", direction = direction, build_check_type=defines.build_check_type.manual} then
    character.remove_item{name = building, count = 1}
    surface.create_entity{name = building, position = pos, force = "AI", direction = direction}

    -- CASE 4: Success (the OK has to go through rcon.print, or Python never hears about it)
    rcon.print("SUCCESS: Built " .. building .. " (Remaining: " .. (item_count - 1) .. ")")
  else
    -- CASE 5: Obstructed. Say what is in the way, so the failure reasons on the dashboard show WHY
    -- (the build mask should already rule these cells out; a reason here points at a mask bug).
    local box = prototypes.entity[building].collision_box
    local area = {{x + box.left_top.x, y + box.left_top.y}, {x + box.right_bottom.x, y + box.right_bottom.y}}
    local seen, blockers = {}, {}
    for _, e in pairs(surface.find_entities_filtered{area = area}) do
      local label = e.type == "tree" and "tree" or e.name
      if e.type ~= "resource" and not seen[label] then
        seen[label] = true
        blockers[#blockers + 1] = label
      end
    end
    local tile = surface.get_tile(x, y)
    if tile and tile.valid and tile.collides_with("water_tile") then blockers[#blockers + 1] = "water" end
    table.sort(blockers)
    rcon.print("ERROR: Cannot place " .. building .. " at (" .. x .. ", " .. y .. ") facing " .. dir_input
      .. ", blocked by: " .. (#blockers > 0 and table.concat(blockers, ", ") or "nothing found"))
  end
end)

-- Where does each building fit? /placeable <x0> <y0> <building ids...>
-- Same check as /build for every cell of the 17x17 view starting at (x0, y0), so the build mask is exact.
-- Reply: "<id>:<hex>[:<hex>:<hex>:<hex>] ..." 289 bits per rotation (row by row, padded to 37 bytes);
-- one rotation for square buildings, four where turning the building changes its footprint.
commands.add_command("placeable", "", function(event)
    local params = {}
    for word in (event.parameter or ""):gmatch("%S+") do
        table.insert(params, tonumber(word))
    end
    local surface = game.surfaces[1]
    local x0, y0 = params[1], params[2]
    local manual = defines.build_check_type.manual
    local hex = {}
    for i = 0, 15 do hex[i] = string.format("%x", i) end

    local parts = {}
    for p = 3, #params do
        local building = buildings[params[p]]
        if building then
            local box = prototypes.entity[building].collision_box
            local width = box.right_bottom.x - box.left_top.x
            local height = box.right_bottom.y - box.left_top.y
            local rotations = 4
            if math.abs(width - height) < 0.01 and building ~= "offshore-pump" then rotations = 1 end
            local part = {tostring(params[p])}
            for r = 0, rotations - 1 do
                local out, nibble, bits = {}, 0, 0
                for gy = 0, 16 do
                    for gx = 0, 16 do
                        local ok = surface.can_place_entity{name = building, position = {x0 + gx, y0 + gy},
                            force = "AI", direction = r * 4, build_check_type = manual}
                        nibble = nibble * 2 + (ok and 1 or 0)
                        bits = bits + 1
                        if bits == 4 then
                            out[#out + 1] = hex[nibble]
                            nibble, bits = 0, 0
                        end
                    end
                end
                -- 289 bits = 72 nibbles + 1 bit; pad to 37 whole bytes
                out[#out + 1] = hex[nibble * 8]
                out[#out + 1] = "0"
                part[#part + 1] = table.concat(out)
            end
            parts[#parts + 1] = table.concat(part, ":")
        end
    end
    rcon.print(table.concat(parts, " "))
end)

commands.add_command("rotate", "Rotate building at position: /rotate <x> <y> <direction(0-3)>", function(event)
    local params = {}
    for param in string.gmatch(event.parameter or "", "%S+") do
        table.insert(params, param)
    end

    local x = tonumber(params[1])
    local y = tonumber(params[2])
    local dir_input = tonumber(params[3]) or 0

    -- 1. NEW: Direction Map Logic
    local direction_map = {
        [0] = 0,   -- Input 0 -> 0 (North)
        [1] = 4,   -- Input 1 -> 4 (South for 8-way, or East for 16-way)
        [2] = 8,   -- Input 2 -> 8
        [3] = 12   -- Input 3 -> 12
    }

    -- Default to 0 if input is invalid
    local direction = direction_map[dir_input] or 0

    local surface = game.surfaces[1]

    -- Find entity at position
    local entities = surface.find_entities_filtered{
        position = {x, y},
        radius = 0.5
    }

    if #entities == 0 then
        game.print("No entity found at (" .. x .. ", " .. y .. ")")
        return
    end

    -- Usually, the first entity found is the building, but sometimes it might be a ghost or item-on-ground
    -- It is often safer to grab the first one that supports direction
    local entity = entities[1]

    if not entity.supports_direction then
        game.print(entity.name .. " is not rotatable!")
        return
    end

    -- 2. FIX: Actually apply the direction to the entity
    entity.direction = direction

    game.print("Rotated " .. entity.name .. " at (" .. x .. ", " .. y .. ") to direction val: " .. direction)
end)

--Spawn a new Character(AI)
--/spawn
commands.add_command("spawn", "", function(event)
    local surface = game.surfaces[1]

    local character = game.surfaces[1].create_entity{
        name = "character",
        position = {x = 0, y = 0},
        force = "AI"
    }
end)

--mine something and put the items into the characters inventory
--/mine x y
commands.add_command("mine", "", function(event)
    local params = {}
    for word in event.parameter:gmatch("%S+") do
        table.insert(params, tonumber(word))
    end

    local x = params[1] or 0
    local y = params[2] or 0

    --find the character
    local character = game.surfaces[1].find_entities_filtered{
        name = "character",
        force = "AI"
    }[1]

    --find the entity we want to mine: whole target tile, ore/trees/rocks first, never the character
    local candidates = game.surfaces[1].find_entities_filtered{
        area = {{x, y}, {x + 1, y + 1}}
    }
    local entity = nil
    -- Exact tile first: a neighbouring tree overlaps this tile too and used to be chopped instead,
    -- which left a tile in the Python mine mask that had no tree any more.
    for _, exact in ipairs({true, false}) do
        for _, wanted in ipairs({"resource", "tree", "simple-entity"}) do
            for _, e in pairs(candidates) do
                local on_tile = math.floor(e.position.x) == math.floor(x) and math.floor(e.position.y) == math.floor(y)
                if e.valid and e.type == wanted and (on_tile or not exact) then entity = e break end
            end
            if entity then break end
        end
        if entity then break end
    end
    -- Anything else on the tile, but never one of his buildings: picking those up is /deconstruct's job (Dec 2026),
    -- so a MINE stays a MINE and the two show up apart in the action stats
    if not entity then
        for _, e in pairs(candidates) do
            if e.valid and e.type ~= "character" and e.type ~= "character-corpse"
                    and not (e.force and e.force.name == "AI") then entity = e break end
        end
    end

    if not character then
        rcon.print("ERROR: No AI character found")
        return
    end
    if not entity then
        rcon.print("ERROR: Nothing to mine at (" .. x .. ", " .. y .. ")")
        return
    end
    -- mine_entity returns false for ore although the ore WAS mined: the tile still has ore left, so the
    -- entity is not removed. Judge ore by whether its amount went down (or the tile is used up).
    local amount_before = entity.type == "resource" and entity.amount or nil
    local mined = character.mine_entity(entity, true)
    if amount_before and (not entity.valid or entity.amount < amount_before) then
        mined = true
    end
    if mined then
        rcon.print("OK: mined at " .. x .. ", " .. y)
    else
        rcon.print("ERROR: Could not mine at (" .. x .. ", " .. y .. ")")
    end
end)

-- ============================================================================================================
-- WALKING  (/moveto x y)
-- Jimbo walks (no teleport: getting somewhere costs game time, like for a player), along a path from Factorio's
-- own pathfinder, so he goes AROUND his buildings instead of into them.
-- Until Dec 2026 he walked straight along x, then along y, and pushed against whatever stood in the way until
-- the env gave up after 50 steps (2500 ticks!) and nobody ever told him. Run 20261212_183414_linux: lots of
-- "getting stuck on objects", fail_rate_moveto 0.0 all run long >_<
--
-- State per AI character in storage.ai_walk[unit_number] (storage, not a local: a player who joins to watch gets
-- the same state from the save, a local would desync them):
--   pending   path requested, the pathfinder answers a few ticks later (on_script_path_request_finished)
--   walking   following the path's waypoints
--   arrived   within WALK_GOAL_RADIUS of the target
--   no_path   the pathfinder found no way there (water, walled in, target inside a big building, ...)
--   stuck     no progress for WALK_STUCK_TICKS even after asking for a fresh path once
-- /char_info reports it as "walk", the env turns no_path/stuck into a failed moveto.
--
-- The target is a tile from the map head. If he can't stand there (water, under a furnace, in a tree, ...) it's
-- moved to the nearest spot within WALK_SNAP_RADIUS where the character fits, BEFORE asking for a path: he can't
-- see which tiles are walkable, and "walk next to the furnace" is what he means anyway. Run 20261214_042552_linux
-- without this: 17-27% of all walks were no_path, a greedy eval tried 994 walks and 61% of them failed.
-- Still no_path: nothing walkable nearby (middle of a lake) or walled in. He can't learn to avoid those either (run
-- 20261214_155855_linux: a greedy eval sent 488 walks into no_path), so the env masks them for a while (WALK_BLOCK_STEPS).
-- ============================================================================================================
local WALK_GOAL_RADIUS = 1.5     -- close enough (the target is often a building he wants to stand next to)
local WALK_SNAP_RADIUS = 3       -- how far an unwalkable target may be moved (gets out of a 3x3 building/shore)
local WAYPOINT_REACHED = 0.3     -- waypoint done when this close (he walks ~0.15 tiles per tick)
local WALK_AXIS_DEADZONE = 0.15  -- no sideways component below this, so he doesn't zig-zag along a straight line
local WALK_STUCK_TICKS = 30      -- less than 0.1 tiles of progress in this many ticks = blocked

local function walk_storage()
    storage.ai_walk = storage.ai_walk or {}
    storage.ai_walk_requests = storage.ai_walk_requests or {}  -- path request id -> unit_number
    return storage.ai_walk
end

local function find_ai_character()
    return game.surfaces[1].find_entities_filtered{name = "character", force = "AI"}[1]
end

local function stop_walking(character, walk, state)
    walk.state = state
    walk.path = nil
    if character and character.valid then
        character.walking_state = {walking = false, direction = defines.direction.north}
    end
end

local function request_walk_path(character, walk)
    local proto = character.prototype
    local id = character.surface.request_path{
        bounding_box = proto.collision_box,
        collision_mask = proto.collision_mask,
        start = character.position,
        goal = walk.target,
        force = character.force,
        radius = WALK_GOAL_RADIUS,
        entity_to_ignore = character,
        can_open_gates = true,
        pathfind_flags = {cache = false, prefer_straight_paths = true},
    }
    storage.ai_walk_requests[id] = character.unit_number
    walk.request_id = id
    walk.state = "pending"
    walk.path = nil
end

-- (sx, sy) in {-1, 0, 1} -> one of the 8 walking directions
local WALK_DIRECTIONS = {
    ["0,-1"] = defines.direction.north, ["1,-1"] = defines.direction.northeast,
    ["1,0"] = defines.direction.east, ["1,1"] = defines.direction.southeast,
    ["0,1"] = defines.direction.south, ["-1,1"] = defines.direction.southwest,
    ["-1,0"] = defines.direction.west, ["-1,-1"] = defines.direction.northwest,
}

local function axis_sign(d)
    if d > WALK_AXIS_DEADZONE then return 1 elseif d < -WALK_AXIS_DEADZONE then return -1 else return 0 end
end

--/moveto x y   (replies right away; how the walk went shows up in /char_info's "walk")
commands.add_command("moveto", "", function(event)
    local params = {}
    for word in (event.parameter or ""):gmatch("%S+") do
        table.insert(params, tonumber(word))
    end
    if not params[1] or not params[2] then
        rcon.print("ERROR: usage /moveto x y")
        return
    end

    local character = find_ai_character()
    if not character then
        rcon.print("ERROR: No AI character found.")
        return
    end

    -- Centre of the target tile, moved to the nearest spot he fits if he can't stand there (see WALKING)
    local target = {x = math.floor(params[1]) + 0.5, y = math.floor(params[2]) + 0.5}
    local snapped = character.surface.find_non_colliding_position(character.name, target, WALK_SNAP_RADIUS, 0.5)
    if snapped then target = snapped end
    local walks = walk_storage()
    local walk = {target = target, replanned = false}
    walks[character.unit_number] = walk

    local pos = character.position
    if (pos.x - target.x) ^ 2 + (pos.y - target.y) ^ 2 <= WALK_GOAL_RADIUS ^ 2 then
        stop_walking(character, walk, "arrived")
        rcon.print("OK: already there")
        return
    end

    request_walk_path(character, walk)
    rcon.print("OK: walking to " .. target.x .. ", " .. target.y)
end)

script.on_event(defines.events.on_script_path_request_finished, function(event)
    local walks = walk_storage()
    local unit = storage.ai_walk_requests[event.id]
    if not unit then return end  -- not one of ours
    storage.ai_walk_requests[event.id] = nil

    local walk = walks[unit]
    if not walk or walk.request_id ~= event.id then return end  -- a newer /moveto replaced this walk

    if event.try_again_later then
        walk.retry = true  -- pathfinder busy: on_tick asks again
    elseif event.path and #event.path > 0 then
        walk.path = {}
        for i, wp in ipairs(event.path) do
            walk.path[i] = {x = wp.position.x, y = wp.position.y}
        end
        walk.index = 1
        walk.state = "walking"
        walk.check_tick = event.tick
        walk.check_pos = nil
    else
        walk.state = "no_path"
    end
end)

-- Every tick: walk towards the current waypoint, detect being blocked
script.on_event(defines.events.on_tick, function(event)
    if not storage.ai_walk then return end
    for unit, walk in pairs(storage.ai_walk) do
        local character = game.get_entity_by_unit_number(unit)
        if not (character and character.valid) then
            storage.ai_walk[unit] = nil
        elseif walk.retry then
            walk.retry = nil
            request_walk_path(character, walk)
        elseif walk.state == "walking" then
            local pos = character.position

            -- Next waypoint(s) already reached? (several can be within reach on a straight stretch)
            local wp = walk.path[walk.index]
            while wp and (pos.x - wp.x) ^ 2 + (pos.y - wp.y) ^ 2 <= WAYPOINT_REACHED ^ 2 do
                walk.index = walk.index + 1
                wp = walk.path[walk.index]
            end

            if not wp then
                stop_walking(character, walk, "arrived")
            else
                local dir = WALK_DIRECTIONS[axis_sign(wp.x - pos.x) .. "," .. axis_sign(wp.y - pos.y)]
                if dir then
                    character.walking_state = {walking = true, direction = dir}
                end

                -- Blocked? (something got built into the path, or the pathfinder's path clips a corner)
                walk.check_pos = walk.check_pos or {x = pos.x, y = pos.y}
                if event.tick - walk.check_tick >= WALK_STUCK_TICKS then
                    local moved2 = (pos.x - walk.check_pos.x) ^ 2 + (pos.y - walk.check_pos.y) ^ 2
                    if moved2 < 0.01 then
                        if walk.replanned then
                            stop_walking(character, walk, "stuck")
                        else
                            walk.replanned = true  -- one fresh path from where he is now
                            character.walking_state = {walking = false, direction = defines.direction.north}
                            request_walk_path(character, walk)
                        end
                    end
                    walk.check_tick = event.tick
                    walk.check_pos = {x = pos.x, y = pos.y}
                end
            end
        end
    end
end)

--gives the character an item from the index (for debug)
--/give <itemindex(1-52)> <amount>
commands.add_command("give", "", function(event)
    local surface = game.surfaces[1]

    local characters = surface.find_entities_filtered{
        name = "character",
        force = "AI"
    }

    local character = characters[1]

    local params = {}
    for word in string.gmatch(event.parameter, "%S+") do
        table.insert(params, word)
    end

    -- Pairs of item id and count
    for i = 1, #params, 2 do
        local id = tonumber(params[i])
        local count = tonumber(params[i + 1])

        if id and count and item_list[id] then
            local inserted = character.insert{name = item_list[id], count = count}
            game.print("Gave Char: " .. inserted .. "x " .. item_list[id])
        else
            game.print("Invalid itemparams: " .. (params[i] or "nil") .. " " .. (params[i + 1] or "nil"))
        end
    end
end)

--Let the character craft an item
--/craft <itemindex(1-52)> <amount>
commands.add_command("craft", "", function(event)
    local surface = game.surfaces[1]

    local characters = surface.find_entities_filtered{
        name = "character",
        force = "AI"
    }

    local character = characters[1]

    local params = {}
    for word in string.gmatch(event.parameter or "", "%S+") do
        table.insert(params, word)
    end

    if not character then
        rcon.print("ERROR: No AI character found")
        return
    end

    if #params < 2 then
        rcon.print("ERROR: Usage: /craft <recipe_id> <count>")
        return
    end

    local recipe_id = tonumber(params[1])
    local count = tonumber(params[2])

    if not recipe_id or not count then
        rcon.print("ERROR: Invalid craftparam")
        return
    end

    if craft_exclude[recipe_id] then
        rcon.print("ERROR: Item ID " .. recipe_id .. " cannot be crafted!")
        return
    end

    if not item_list[recipe_id] then
        rcon.print("ERROR: Invalid recipe ID!")
        return
    end

    local recipe_name = item_list[recipe_id]

    -- Check if recipe is researched
    local ai_force = game.forces["AI"]
    local recipe = ai_force.recipes[recipe_name]

    if not recipe or not recipe.enabled then
        rcon.print("ERROR: Recipe " .. recipe_name .. " not researched yet!")
        return
    end

    --crafting method
    local crafted = character.begin_crafting{recipe = recipe_name, count = count}

    if crafted > 0 then
        rcon.print("OK: char crafts " .. crafted .. "x " .. recipe_name)
    else
        rcon.print("ERROR: no materials for " .. recipe_name)
    end
end)

-- The character's position and inventory (and the game tick), as JSON
commands.add_command("char_info", "", function(event)
  local surface = game.surfaces[1]

  -- Find AI Character
  local ai_characters = surface.find_entities_filtered{
    name = "character",
    force = "AI"
  }

  if #ai_characters == 0 then
    -- Return an empty/error object as JSON
    local error_response = json.encode({status = "FAILED", message = "No AI Character found."})
    rcon.print(error_response)
    return
  end

  local character = ai_characters[1]
  local pos = character.position
  local inventory = character.get_main_inventory()

  -- Data container to return
  -- How the last /moveto went (see WALKING): idle / pending / walking / arrived / no_path / stuck
  local walk = storage.ai_walk and storage.ai_walk[character.unit_number]

  local result = {
    pos = {x = pos.x, y = pos.y},
    tick = game.tick,
    walk = walk and walk.state or "idle",
    crafting = character.crafting_queue_size,  -- hand crafts still queued (waiting for those is free: idle_wait)
    inventory = {}
  }

  if inventory and not inventory.is_empty() then
    local slot_count = #inventory

    for i = 1, slot_count do
      local stack = inventory[i]
      if stack.valid_for_read then
        local name = stack.name
        local count = stack.count

        -- Collect items into a single list of objects (better for Python parsing)
        table.insert(result.inventory, {name = name, count = count})
      end
    end
  end

  -- Encode to JSON string and print via rcon
  local json_result = helpers.table_to_json(result)
  rcon.print(json_result)
end)

--Insert items from the character into a machine
--/insert x y <itemindex(1-52)> <amount>
commands.add_command("insert_into", "AI Character inserts items into machine: /insert <item_id> <count> <x> <y>", function(event)
    local surface = game.surfaces[1]

    -- Parse Parameter
    local params = {}
    for param in string.gmatch(event.parameter or "", "%S+") do
        table.insert(params, param)
    end

    local x = tonumber(params[1])
    local y = tonumber(params[2])
    local item_id = tonumber(params[3])
    local count = tonumber(params[4])

    local item_name = item_list[item_id]
    if not item_name then
        rcon.print("ERROR: Invalid Item ID!")
        return
    end

    -- Find the AI character
    local ai_characters = surface.find_entities_filtered{
        name = "character",
        force = "AI"
    }

    local character = ai_characters[1]
    if not character then
        rcon.print("ERROR: No AI character found")
        return
    end

    -- (was insert_exclude[recipe_id]: recipe_id is undefined in this command)
    if insert_exclude[item_id] then
        rcon.print("ERROR: Item ID " .. item_id .. " cannot be inserted!")
        return
    end

    -- Does the character have the item? Up to <count> of it: what he has if that's less (Dec 2026, the env asks
    -- for 5 fuel / 10 of anything else per INSERT_INTO, see GNNtoFactorio.py)
    local item_count = character.get_item_count(item_name)
    if item_count < 1 then
        rcon.print("ERROR: char has 0x " .. item_name .. "!")
        return
    end
    count = math.min(count, item_count)

    -- Find the machine on that tile
    local entities = surface.find_entities_filtered{
        area = {{x, y}, {x + 1, y + 1}},  -- whole target tile (was a 0.5 radius around the tile corner)
    }

    local machine = pick_machine(entities)
    if not machine then
        rcon.print("ERROR: no machine found at (" .. x .. ", " .. y .. ")")
        return
    end
    if machine.name == "character" then
        rcon.print("ERROR: Cannot insert into character!")
        return
    end
    -- BUG FIX: only furnace_source / assembling_machine_input / chest were tried, never the FUEL slot,
    -- so coal could not be put into furnaces or burner drills and no burner machine could ever run.
    -- LuaEntity.insert picks the right inventory itself (fuel -> fuel slot, ore -> source, ...).
    local inserted = machine.insert{name = item_name, count = count}

    if inserted > 0 then
        -- Take them out of the character's inventory
        character.remove_item{name = item_name, count = inserted}
        rcon.print("OK: inserted " .. inserted .. "x " .. item_name .. " into " .. machine.name)
    else
        rcon.print("ERROR: insert failed (" .. item_name .. " into " .. machine.name .. ")")
    end
end)

--change recipe of a machine
--/c_recipe x y <itemindex(1-52)>
commands.add_command("c_recipe", "Set recipe in machine: /c_recipe <x> <y> <recipe_id>", function(event)
    local surface = game.surfaces[1]

    -- Parse Parameters
    local params = {}
    for param in string.gmatch(event.parameter or "", "%S+") do
        table.insert(params, param)
    end

    local x = tonumber(params[1])
    local y = tonumber(params[2])
    local recipe_id = tonumber(params[3])

    if not x or not y or not recipe_id then
        rcon.print("ERROR: Invalid syntax. Use: /c_recipe <x> <y> <recipe_id>")
        return
    end

    -- Check excluded/invalid recipes
    if recipe_exclude[recipe_id] then
        rcon.print("ERROR: Item ID " .. recipe_id .. " is not a recipe!")
        return
    end

    local recipe_name = item_list[recipe_id]
    if not recipe_name then
        rcon.print("ERROR: Invalid Recipe ID!")
        return
    end

    -- 1. Use the filter to Find ONLY Assembling Machines
    -- This prevents picking up belts, inserters, or items on the ground
    local entities = surface.find_entities_filtered{
        area = {{x, y}, {x + 1, y + 1}},  -- whole target tile (was a 0.5 radius around the tile corner)
        type = "assembling-machine"
    }

    if #entities == 0 then
        rcon.print("ERROR: No Assembling Machine found at (" .. x .. ", " .. y .. ")")
        return
    end

    local machine = entities[1]

    -- 2. Set the recipe (unchanged mechanism; wrapped so a Lua error is reported instead of swallowed)
    -- Factorio 2.0: LuaEntity has no writable `recipe` key ("LuaEntity doesn't contain key recipe"),
    -- the API is set_recipe()/get_recipe().
    local ok, removed = pcall(function() return machine.set_recipe(recipe_name) end)
    if not ok then
        rcon.print("ERROR: setting recipe failed: " .. tostring(removed))
        return
    end

    -- set_recipe() takes the old contents out of the machine and returns them as a list. Give them back to
    -- the agent, like the game does for a player (they used to be lost). What does not fit is dropped next
    -- to the machine.
    local character = surface.find_entities_filtered{name = "character", force = "AI"}[1]
    for _, item in pairs(removed or {}) do
        local stack = {name = item.name, count = item.count, quality = item.quality}
        if character then
            stack.count = stack.count - character.insert(stack)
        end
        if stack.count > 0 then
            surface.spill_item_stack{position = machine.position, stack = stack}
        end
    end

    -- 3. Verify it worked
    local current = machine.get_recipe()
    if current and current.name == recipe_name then
        rcon.print("OK: Recipe " .. recipe_name .. " set in " .. machine.name .. " at (" .. x .. ", " .. y .. ")")
    else
        rcon.print("ERROR: Recipe '" .. recipe_name .. "' is incompatible with " .. machine.name)
    end
end)

-- Pick one of his buildings back up: /deconstruct x y
-- Like a player mining a building: the building and whatever is inside it (fuel, ore, plates) go into his
-- inventory, and what doesn't fit is dropped next to him (mine_entity with force = true). Only his own buildings
-- (pick_machine), never ore, trees or the map's stuff: that's still /mine. Before Dec 2026 nothing he placed could
-- ever be moved again, so one drill put down facing nowhere was a lost episode with the vanilla kit.
commands.add_command("deconstruct", "Pick up the AI's building on a tile: /deconstruct <x> <y>", function(event)
    local params = {}
    for word in (event.parameter or ""):gmatch("%S+") do
        table.insert(params, tonumber(word))
    end
    local x, y = params[1], params[2]
    if not x or not y then
        rcon.print("ERROR: Invalid syntax. Use: /deconstruct <x> <y>")
        return
    end

    local surface = game.surfaces[1]
    local character = surface.find_entities_filtered{name = "character", force = "AI"}[1]
    if not character then
        rcon.print("ERROR: No AI character found")
        return
    end

    local machine = pick_machine(surface.find_entities_filtered{area = {{x, y}, {x + 1, y + 1}}, force = "AI"})
    if not machine then
        rcon.print("ERROR: No building of his at (" .. x .. ", " .. y .. ")")
        return
    end

    -- Its position as /scan_entities reports it, so the env can forget that this machine ever worked
    local name, px, py = machine.name, machine.position.x, machine.position.y
    local ok, mined = pcall(function() return character.mine_entity(machine, true) end)
    if ok and mined then
        rcon.print("OK: picked up " .. name .. " at " .. px .. " " .. py)
    else
        rcon.print("ERROR: Could not pick up " .. name .. " at (" .. x .. ", " .. y .. ")"
            .. (ok and "" or (": " .. tostring(mined))))
    end
end)

--take all items out of a machine
--/take x y
commands.add_command("take", "Take items from machine: /take <x> <y>", function(event)
    local surface = game.surfaces[1]

    -- Parse Parameter
    local params = {}
    for param in string.gmatch(event.parameter or "", "%S+") do
        table.insert(params, param)
    end

    local x = tonumber(params[1])
    local y = tonumber(params[2])

    --find the character
    local characters = surface.find_entities_filtered{
        name = "character",
        force = "AI"
    }

    local character = characters[1]

    -- Find the machine on that tile
    local entities = surface.find_entities_filtered{
        area = {{x, y}, {x + 1, y + 1}},  -- whole target tile (was a 0.5 radius around the tile corner)
    }

    if not character then
        rcon.print("ERROR: No AI character found")
        return
    end

    local machine = pick_machine(entities)
    if not machine then
        rcon.print("ERROR: No machine at (" .. x .. ", " .. y .. ") found!")
        return
    end
    if machine.name == "character" then
        rcon.print("ERROR: Cannot take items from character!")
        return
    end
    -- Only OUTPUT inventories. Taking from fuel / source / input slots used to undo the agent's own
    -- inserts (coal went back out of the drill it just fuelled). The inventory ids overlap between
    -- entity types, so pick them per type instead of trying every id on every machine.
    local inventory_types = {}
    if machine.type == "furnace" then
        inventory_types = {defines.inventory.furnace_result}
    elseif machine.type == "assembling-machine" then
        inventory_types = {defines.inventory.assembling_machine_output}
    elseif machine.type == "container" then
        inventory_types = {defines.inventory.chest}
    end

    local items_taken = false

    for _, inv_type in pairs(inventory_types) do
        local inventory = machine.get_inventory(inv_type)

        if inventory and not inventory.is_empty() then
            for i = 1, #inventory do
                local stack = inventory[i]
                if stack.valid_for_read then
                    local item_name = stack.name
                    local item_count = stack.count


                    local inserted = character.insert{name = item_name, count = item_count}

                    if inserted > 0 then
                        if machine.type == "container" and inserted < item_count then
                            stack.count = item_count - inserted  -- his pockets are full, the rest stays in the chest
                        else
                            stack.clear()
                        end
                        game.print("Took " .. inserted .. "x " .. item_name .. " from " .. machine.name)
                        items_taken = true
                    end
                end
            end
        end
    end

    if items_taken then
        rcon.print("OK: took items from " .. machine.name)
    else
        rcon.print("ERROR: No items found in " .. machine.name .. " at (" .. x .. ", " .. y .. ")")
    end
end)

commands.add_command("resetsurface", "", function(event)
    game.delete_surface("Test Surface")
end)

commands.add_command("reset", "", function(event)
    local surface = game.surfaces[1]

    local force_name = "AI"
    if not game.forces[force_name] then
        local new_force = game.create_force(force_name)
    end

    --Spawn in New Character at the start of the Game
    local character = game.surfaces[1].create_entity{
        name = "character",
        position = {x = 0, y = 0},
        force = "AI"
    }

    ai_research_queue = AI_RESEARCH_QUEUE
    ai_research_index = 1
    ai_research_max_queue = 5



    surface.request_to_generate_chunks({0, 0}, 4)
    surface.force_generate_chunk_requests()

    local types = {
        "assembling-machine",
        "furnace",
        "mining-drill",
        "transport-belt",
        "underground-belt",
        "chemical-plant",
        "inserter",
        "boiler",
        "generator",
        "oil-refinery",
        "lab",
        "offshore-pump",
        "pipe",
        "pipe-to-ground",
        "electric-pole",
        "splitter",
        "pump"
    }

    -- (AI buildings are not deleted here: every episode loads a fresh copy of the map anyway)

    -- Forget the old character's walk (and its pending path requests)
    storage.ai_walk = {}
    storage.ai_walk_requests = {}

    -- Delete AI characters
    for _, entity in pairs(surface.find_entities_filtered{name = "character", force = "AI"}) do
        entity.die()
    end

    -- Delete corpses
    for _, corpse in pairs(surface.find_entities_filtered{type = "character-corpse"}) do
        corpse.destroy()
    end

    -- Set game speed
    game.speed = 10  -- tick mode: only sets how fast each /advance finishes; 10 was the measured sweet spot for 7 servers

    -- Spawn new AI character
    surface.create_entity{
        name = "character",
        position = {x = 0, y = 0},
        force = "AI"
    }

    -- Reset AI Force techs and queue
    local force = game.forces["AI"]
    if force then
        -- Reset AI research index
        ai_research_index = 1

        -- Empty research queue
        force.research_queue = {}

        -- Reset all techs
        for _, tech in pairs(force.technologies) do
            tech.researched = false
        end

        -- Set starting techs researched
        local starting_techs = {
            "electronics",
            "steam-power",
            "automation-science-pack"
        }
        for _, tech_name in pairs(starting_techs) do
            local tech = force.technologies[tech_name]
            if tech then
                tech.researched = true
            end
        end

        -- Start first AI research from the predefined list, skip starting techs
        while ai_research_index <= #AI_RESEARCH_QUEUE do
            local first_tech_name = AI_RESEARCH_QUEUE[ai_research_index]
            local tech = force.technologies[first_tech_name]

            if tech and not tech.researched and not table.contains(starting_techs, first_tech_name) then
                force.add_research(tech)
                force.print("AI reset complete. First tech queued: " .. first_tech_name)
                ai_research_index = ai_research_index + 1
                break
            end

            ai_research_index = ai_research_index + 1
        end
    else
        game.print("AI force not found!")
    end
end)

-- Helper function to check if a table contains a value
function table.contains(tbl, val)
    for _, v in pairs(tbl) do
        if v == val then return true end
    end
    return false
end

commands.add_command("speed", "", function(event)
    if event.parameter then
        game.speed = tonumber(event.parameter)
        game.print("Game speed set to: " .. game.speed)
    else
        game.print("Current game speed: " .. game.speed)
    end
end)

commands.add_command("jimbo_button", "", function(event)
    local player = game.players[event.player_index]

    if player.gui.top.camera_button then
        player.gui.top.camera_button.destroy()
    else
        local button = player.gui.top.add{
            type = "button",
            name = "Jimbo_button",
            caption = "Jimbo Cam"
        }
    end
end)

script.on_event(defines.events.on_gui_click, function(event)
    if event.element.name == "Jimbo_button" then
        local player = game.players[event.player_index]
        local surface = game.surfaces[1]

        local bot = surface.find_entities_filtered{name="character", force="AI"}[1]

        if bot then
            if player.gui.left.camera_frame then
                player.gui.left.camera_frame.destroy()
            else
                local frame = player.gui.left.add{
                    type = "frame",
                    name = "camera_frame",
                    caption = "Jimbo Camera",
                    direction = "vertical"
                }

                local camera = frame.add{
                    type = "camera",
                    name = "Jimbo_camera",
                    position = bot.position,
                    surface_index = 1,
                    zoom = 0.75
                }

                camera.style.minimal_width = 300
                camera.style.minimal_height = 300

                if bot.valid then
                    camera.entity = bot
                end
            end
        else
            player.print("Kein AI-Bot gefunden!")
        end
    end
end)

commands.add_command("ai_r", "Add technology to AI research queue", function(event)
  local tech_name = event.parameter
  if not tech_name or tech_name == "" then
    game.print("Usage: /ai_research <technology_name>")
    return
  end

  local force = game.forces["AI"]
  if not force then
    game.print("Force 'AI' not found")
    return
  end

  local tech = force.technologies[tech_name]
  if tech and not tech.researched then
    force.add_research(tech_name)
    game.print("Technology '" .. tech_name .. "' added to AI research queue")
  elseif tech and tech.researched then
    game.print("Technology '" .. tech_name .. "' is already researched")
  else
    game.print("Technology '" .. tech_name .. "' not found")
  end
end)

-- /fill_queue: put the next technology of AI_RESEARCH_QUEUE into the research queue (by hand, for testing)
commands.add_command("fill_queue", "Fill AI research queue with next 5 technologies.", function(event)
    local force = game.forces["AI"]
    if not force then
        game.print("Force 'AI' not found")
        return
    end

    local added_count = 0
    while added_count < 1 and ai_research_index <= #AI_RESEARCH_QUEUE do
        local tech_name = AI_RESEARCH_QUEUE[ai_research_index]
        local tech = force.technologies[tech_name]

        if tech and not tech.researched then
            force.add_research(tech)
            added_count = added_count + 1
            game.print("Added to AI queue: " .. tech_name)
        end

        ai_research_index = ai_research_index + 1
    end

    game.print("Added " .. added_count .. " technologies to AI queue.")
end)

-- When a research finishes, queue the next one from AI_RESEARCH_QUEUE
script.on_event(defines.events.on_research_finished, function(event)
    local tech = event.research
    local force = tech.force
    if force.name ~= "AI" then return end

    -- Start techs are researched by /reset itself, they don't move the queue
    if AI_START_TECHS[tech.name] then
        force.print("Skipped AI research trigger for start tech: " .. tech.name)
        return
    end

    -- Queue exactly one more
    local added_count = 0
    while added_count < 1 and ai_research_index <= #AI_RESEARCH_QUEUE do
        local next_tech_name = AI_RESEARCH_QUEUE[ai_research_index]
        local next_tech = force.technologies[next_tech_name]

        if next_tech and not next_tech.researched then
            force.add_research(next_tech)
            added_count = 1
            force.print("Added next AI research: " .. next_tech_name)
        end

        ai_research_index = ai_research_index + 1
    end
end)

commands.add_command("reset_ai_index", "Reset AI research index to start of the list.", function(event)
    ai_research_index = 1
    game.print("AI research index reset to 1.")
end)

-- ============================================================
-- /power_tier: stage 3 starts (stages.py). Jimbo doesn't have to make power for now, only to connect things:
--   - "automation" (assembling machine 1) and "electric-mining-drill" count as researched for the AI force
--     (poles and electric inserters come with "electronics", a starting tech, see /reset)
--   - he gets ONE electric-energy-interface: the base game's endless generator (500 GW), 2x2, placed and wired
--     up with poles like any other machine
-- /reset takes the research back for the next episode. Calling it twice gives a second interface, so the env
-- calls it once per episode.
-- ============================================================
commands.add_command("power_tier", "", function(event)
    local force = game.forces["AI"]
    local character = game.surfaces[1].find_entities_filtered{name = "character", force = "AI"}[1]
    if not force or not character then
        rcon.print("ERROR: No AI force or character")
        return
    end
    for _, name in pairs({"automation", "electric-mining-drill"}) do
        local tech = force.technologies[name]
        if tech then tech.researched = true end
    end
    local given = character.insert{name = "electric-energy-interface", count = 1}
    rcon.print("OK: power tier, interfaces given: " .. given)
end)

-- ============================================================
-- /save_state <name>: the server writes the running game to saves/<name>.zip, buildings, character, research and all.
-- Another episode can start from that file later (restarts.py). It takes ~0.1 s and also works while the game is
-- paused; the reply comes before the file is done (Actor.save_game waits for it)
-- ============================================================
commands.add_command("save_state", "", function(event)
    local name = (event.parameter or ""):match("^[%w_%-]+$")
    if not name then
        rcon.print("ERROR: usage /save_state <name>")
        return
    end
    game.server_save(name)
    rcon.print("OK: saving " .. name)
end)

-- ============================================================
-- Fixed game time per agent step (used when TICKS_PER_STEP > 0)
-- /tick_mode <n>  : n > 0 pauses the game between agent steps, n = 0 runs freely (old behaviour)
-- /advance <n>    : run exactly n ticks, then pause again
-- /ticks_left     : ticks still to run from the last /advance
-- ============================================================
commands.add_command("tick_mode", "", function(event)
    local n = tonumber(event.parameter or "0") or 0
    game.ticks_to_run = 0
    game.tick_paused = (n > 0)
    rcon.print("OK: tick_paused=" .. tostring(game.tick_paused))
end)

commands.add_command("advance", "", function(event)
    local n = math.max(0, math.floor(tonumber(event.parameter or "0") or 0))
    game.ticks_to_run = n
    rcon.print("OK: advance " .. n)
end)

commands.add_command("ticks_left", "", function(event)
    rcon.print(tostring(game.ticks_to_run))
end)