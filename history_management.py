
import copy
import uuid

# ia used to produce code comments written by humans and small addition to the code done by hand too
class PatientHistory:

    def __init__(self, initial_values):
        self.nodes = {}

        root_id = str(uuid.uuid4()) # we use uuid as an easy mean to have ids easly
        
        # Struct of a node in the tree (implemented as a graph)
        self.nodes[root_id] = {
            "id": root_id,
            "parent_id": None,
            "children": [],
            "id_in_parent_child_list": -1,
            "came_back_from_child":-1, # used to redo on the last child if done an undo
            "description": "Initial patient",
            "changes": {},
            "values": copy.deepcopy(initial_values),
        }
        # initialization
        self.current_id = root_id
        self.root_id = root_id

    @property
    def patient(self):
        return copy.deepcopy(
            self.nodes[self.current_id]["values"]
        )

    def update(self, changes, description=None):
        if description == None:
            description = "Patient modification"
        print(f"history update n°{len(self.nodes)}: ", description)
        current = self.nodes[self.current_id] # gets current node

        new_values = copy.deepcopy(current["values"]) # we make a copy
        actual_changes = {}

        for key, value in changes.items():
            if key in new_values and new_values[key] != value:
                actual_changes[key] = {
                    "old": new_values[key],
                    "new": value,
                }
            new_values[key] = copy.deepcopy(value)   # own copy: a list changed later by a window must not change the history

        if not actual_changes: # if no change do nothing to the history
            return self.current_id

        new_id = str(uuid.uuid4()) #gets the id of the new node

        self.nodes[new_id] = {
            "id": new_id,
            "parent_id": self.current_id,
            "children": [],
            "id_in_parent_child_list": len(current["children"]), # set id from its parent child list
            "came_back_from_child":-1, # always set by undo so not define in modification
            "description": description,
            "changes": actual_changes,
            "values": new_values,
        }

        current["children"].append(new_id) # adds the node to the history of the old node
        self.current_id = new_id
        self.print_node()
        return new_id

    def undo(self, event=None):
        """
        Undo change so progress from bottom to up of th tree history
        Changes the came_back_from_child value of the parent node in order
        to have redo comme back first or to changes branche if needed
        """
        parent_id = self.nodes[self.current_id]["parent_id"] # climbs toward the root of the tree

        if parent_id is not None:
            
            # sets its id from its parent node list of children
            self.nodes[parent_id]["came_back_from_child"] = self.nodes[self.current_id]["id_in_parent_child_list"]
            self.current_id = parent_id
            if parent_id == self.root_id:
                print("We are back at the root")
            self.print_node()
        
        return self.patient

    def redo(self, event=None, child_index=None):
        """
        redo an undonne change prioritize last undo but it's possible to select another one 
        then child_index signifies wich undo we want :
        0 for the last undo
        1 for the one before last
        2 for the one before the one before last
        ... 
        and len(children) for the first undo ever made

        other negative value behave like going to the futur if is in the history  :
        the -1 the undo made after having descended in the branch
        the -2 the the second
        ...
        the -n where is the n such as came_back_from_child_id - n = len(children)-1 is the last futur undo already made

        """

        children = self.nodes[self.current_id]["children"]
        if not children: # fails if no children
            print("Cannot redo last change reached")
            return self.patient

        came_back_from_child_id = self.nodes[self.current_id]["came_back_from_child"]

        #calculates the index as the doc says
        if child_index == None:
            child_index = came_back_from_child_id
        elif 0 < child_index <= came_back_from_child_id and child_index <= -1 and came_back_from_child_id - child_index < len(children):
            child_index = came_back_from_child_id - child_index
        
        
        # final check in case wrong value
        if 0 <= child_index < len(children):
            self.current_id = children[child_index]
        else :
            raise ValueError(f"Invalid children index child_index after calc :{child_index}, len(children) :{len(children)}, came_back_from_child_id :{came_back_from_child_id}")
        self.print_node()
        return self.patient

    def checkout(self, node_id):
        """
        To acces node by id mostly not used unless an hystory complete is displayed
        """
        if node_id not in self.nodes:
            raise ValueError("Unknown history node")

        self.current_id = node_id
        return self.patient

    def get_history(self):
        return self.nodes
    
    def print_node(self, node_id=None):
        if node_id == None:
            node_id = self.current_id
        print("came_back_from_child :", self.nodes[node_id]["came_back_from_child"], "id_in_parent_child_list :", self.nodes[node_id]["id_in_parent_child_list"])
