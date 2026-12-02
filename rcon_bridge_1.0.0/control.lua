-- control.lua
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
        entity_data.input_count = inv_count(entity.get_inventory(defines.inventory.assembling_machine_input))
        entity_data.output_count = inv_count(entity.get_inventory(defines.inventory.assembling_machine_output))
    elseif entity.type == "lab" then
        entity_data.input_count = inv_count(entity.get_inventory(defines.inventory.lab_input))
    end
end

local function scan_entities()
    local entities_list = {}
    local surface = game.surfaces[1]

    -- Alle Entities finden (kannst mehrere types hinzufügen)
	local entities = surface.find_entities_filtered{
		position = {0, 0},  -- Spawn position (oder player position wenn jemand online)
		radius = 128,  -- Scan Radius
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
            "pump"
		}
	}

    for _, entity in pairs(entities) do
        local entity_data = {}

        -- BASIS DATEN (für alle)
        entity_data.machine_name = entity.name
        entity_data.x = entity.position.x
        entity_data.y = entity.position.y
		--entity_data.bounding_box = entity.bounding_box

        --Assembling Machine1
        if entity.name == "assembling-machine-1" then
			entity_data.status = entity.status or 0 --active state
			--entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
        end

		if entity.name == "oil-refinery" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "chemical-plant" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		--Stone Furnace
        if entity.type == "furnace" then
			entity_data.status = entity.status or 0 --active state
			--entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
        end

		--Burner Miner
        if entity.type == "mining-drill" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
        end

		--Yellow Transport Belt
		if entity.type == "transport-belt" then
			--entity_data.status = entity.status or "None" --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		--Yellow Transport Belt
		if entity.type == "underground-belt" then
			--entity_data.status = entity.status or "None" --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.type == "inserter" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "boiler" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "steam-engine" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "lab" then
			entity_data.status = entity.status or 0 --active state
			--entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "offshore-pump" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "pipe" then
			--entity_data.status = entity.status or "None" --active state
			--entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.name == "pipe-to-ground" then
			--entity_data.status = entity.status or "None" --active state
			entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

		if entity.type == "electric-pole" then
			--entity_data.status = entity.status or 0 --active state
			--entity_data.rotation = entity.direction or "None" --rotation
			--entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
		end

        if entity.type == "pump" then
			entity_data.status = entity.status or 0 --active state
			entity_data.rotation = entity.direction or "None" --rotation
			entity_data.energy = (entity.energy == 0) and "False" or "True" --energy
			--entity_data.recipe_name = entity.get_recipe() and entity.get_recipe().name or "No Recipe" --recipe
			--entity_data.is_crafting = entity.is_crafting() or "False" --is crafting?
			--entity_data.products_finished = entity.products_finished or "None" --products finished
			--entity_data.mining_target = entity.mining_target and entity.mining_target.name or "none"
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

    -- Alle Entities finden (kannst mehrere types hinzufügen)
	local entities = surface.find_entities_filtered{
		position = {0, 0},
		radius = 10000,  -- Scan Radius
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
            "pump"
		}
	}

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

    --Going through Science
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

-- Neuer RCON Command für Assembler
commands.add_command("scan_entities", "Returns JSON list of assemblers", function(event)
    local json_str = scan_entities()
    if event.player_index == nil then
        rcon.print(json_str)
    else
        game.players[event.player_index].print(json_str)
    end
end)


-- Neuer RCON Command für Assembler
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

-- Old RCON Bridge File End --

-- control.lua
--local json = require("json")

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

local moving_characters = {}

local buildings = {
  "storage-tank",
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
    [1] = "storage-tank",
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
    [51] = "basic-oil-processing"
}

local recipe_exclude = {
    [46] = true,  -- wood
    [49] = true,  -- iron-ore
    [50] = true,  -- copper-ore
    [47] = true,  -- coal
    [48] = true,  -- stone
    -- Füge hier weitere IDs hinzu die keine Rezepte sind
}

-- DANN die Exclude-Liste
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


-- Pick the building on a tile, skipping ore, trees, rocks, items on the ground and characters
local NON_MACHINE_TYPES = {["resource"]=true, ["tree"]=true, ["simple-entity"]=true,
                           ["item-entity"]=true, ["character"]=true, ["character-corpse"]=true}
local function pick_machine(entities)
    for _, e in pairs(entities) do
        if e.valid and not NON_MACHINE_TYPES[e.type] then return e end
    end
    return nil
end

--Build something and remove it out of the characters inventory command
--/build x y <index(1-31)> <direction(0-3)>
--Build something and remove it out of the characters inventory command
--/build x y <index(1-31)> <direction(0-3)>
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

    -- CASE 4: Success (Crucial Fix: Send confirmation to RCON)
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
    if not entity then
        for _, e in pairs(candidates) do
            if e.valid and e.type ~= "character" and e.type ~= "character-corpse" then entity = e break end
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

--makes the character move to a point
--/moveto x y
commands.add_command("moveto", "", function(event)
    local params = {}
    for word in event.parameter:gmatch("%S+") do
        table.insert(params, tonumber(word))
    end

    local target_x = math.floor(params[1] or 0)
    local target_y = math.floor(params[2] or 0)

    local character = game.surfaces[1].find_entities_filtered{
        name = "character",
        force = "AI"
    }[1]

    if character then
        moving_characters[character.unit_number] = {
            character = character,
            target = {x = target_x, y = target_y}
        }

        game.print("char walks to: " .. target_x .. ", " .. target_y)
    end
end)

--Move Logic
--on_tick
--First walk to the X coord till near atleast 1 tile the dest
--Then walk to the Y coord till near atleast 1 tile the dest
--If near then TP to the dest x y
script.on_event(defines.events.on_tick, function(event)
    for id, data in pairs(moving_characters) do
        local character = data.character
        local target = data.target

        if character and character.valid then
            local char_x = math.floor(character.position.x)
            local char_y = math.floor(character.position.y)

            --game.print("Character: " .. char_x .. "," .. char_y .. " | Ziel: " .. target.x .. "," .. target.y)

            local diff_x = math.abs(char_x - target.x)
            local diff_y = math.abs(char_y - target.y)

            --arrived at location?
            if diff_x <= 0.5 and diff_y <= 0.5 then
                moving_characters[id] = nil
                --character.teleport({x = target.x + 0.5, y = target.y + 0.5})
                character.walking_state = {walking = false}
                game.print("arrived at position")

            else
                local direction

                --X
                if diff_x > 0.5 then
                    if target.x < char_x then
                        direction = defines.direction.west
                    else
                        direction = defines.direction.east
                    end
                --Y
                elseif diff_y > 0.5 then
                    if target.y < char_y then
                        direction = defines.direction.north
                    else
                        direction = defines.direction.south
                    end
                end

                character.walking_state = {walking = true, direction = direction}
            end
        end
    end
end)

--gives the character an item from the index (for debug)
--/give <itemindex(1-52)> <amount>
commands.add_command("give", "", function(event)
    local surface = game.surfaces[1]
    --local player = game.get_player(event.player_index)

    local characters = surface.find_entities_filtered{
        name = "character",
        force = "AI"
    }

    local character = characters[1]

    local params = {}
    for word in string.gmatch(event.parameter, "%S+") do
        table.insert(params, word)
    end

    -- Verarbeite Paare von ID und Count
    for i = 1, #params, 2 do
        local id = tonumber(params[i])
        local count = tonumber(params[i + 1])

        if id and count and item_list[id] then
            --give item method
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

--Gives character information
--Position and Inventory
-- Gives character information
-- Position and Inventory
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
  local result = {
    pos = {x = pos.x, y = pos.y},
    tick = game.tick,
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
    --local player = game.players[event.player_index]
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

    -- Finde AI Character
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

    -- Prüfe ob Character das Item hat
    local item_count = character.get_item_count(item_name)
    if item_count < count then
        rcon.print("ERROR: char has " .. item_count .. "x " .. item_name .. "!")
        return
    end

    -- Finde Maschine an der Position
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
        -- Entferne Items aus Character Inventar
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

--take all items out of a machine
--/take x y
commands.add_command("take", "Take items from machine: /take <x> <y>", function(event)
    --local player = game.players[event.player_index]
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

    -- Finde Maschine an der Position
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
                        stack.clear()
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

    --local nauvis_settings = game.surfaces["nauvis"].map_gen_settings

    -- Ändere den Seed in den Settings
    --local new_seed = math.random(1, 4294967295)
    --nauvis_settings.seed = new_seed
    --nauvis_settings.peaceful_mode = true
    --nauvis_settings.no_enemies_mode = true
    --nauvis_settings.cliff_settings = {richness = 0}
    --nauvis_settings.height = 1000
    --nauvis_settings.width = 1000
    --nauvis_settings.starting_area = 3
    --
    --
    ---- Erstelle die neue Surface mit den modifizierten Nauvis-Settings
    --local surface = game.create_surface("Test Surface", nauvis_settings)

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

    -- Delete all AI entities (optional, currently commented)
    --for _, type in pairs(types) do
    --    for _, entity in pairs(surface.find_entities_filtered{type = type, force = "AI"}) do
    --        entity.destroy()
    --    end
    --end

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

-- Command: fill_queue (sicher)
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

-- Event: on_research_finished (bereits korrekt, bleibt)
script.on_event(defines.events.on_research_finished, function(event)
    local tech = event.research
    local force = tech.force
    if force.name ~= "AI" then return end

    -- Wenn die Tech in der Startliste ist, nichts tun
    if AI_START_TECHS[tech.name] then
        force.print("Skipped AI research trigger for start tech: " .. tech.name)
        return
    end

    -- Füge genau 1 Tech aus der Liste hinzu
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