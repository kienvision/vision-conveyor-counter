from dataclasses import dataclass
from enum import Enum

@dataclass(eq=True)
class PLCDetails:
    vision_trigger: bool
    vision_model: str
    light_trigger: bool
    plc_status: bool


class PLCState(Enum):
    WAIT_FOR_TRIGGER = 0
    WAIT_FOR_ACK = 1

@dataclass
class TriggerEvent:
    """
    Data class to hold events from PLC.
    
    Attributes:
        vision_trigger (bool): Indicates if the vision trigger is activated.
        light_trigger (bool): Indicates if the light trigger is activated.
    """
    vision_trigger: bool = False
    vision_model: str = ''
    light_trigger: bool = False

