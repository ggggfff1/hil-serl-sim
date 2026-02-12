from experiments.ram_insertion.config import TrainConfig as RAMInsertionTrainConfig
from experiments.usb_pickup_insertion.config import TrainConfig as USBPickupInsertionTrainConfig
from experiments.object_handover.config import TrainConfig as ObjectHandoverTrainConfig
from experiments.egg_flip.config import TrainConfig as EggFlipTrainConfig

# startear add
from experiments.pick_cube_sim.config import TrainConfig as PickCubeTrainConfig
from experiments.so101_pick_cube_sim.config import TrainConfig as So101PickCubeTrainConfig
from experiments.so101_pick_cube_real.config import TrainConfig as So101PickCubeRealTrainConfig

CONFIG_MAPPING = {
                "ram_insertion": RAMInsertionTrainConfig,
                "usb_pickup_insertion": USBPickupInsertionTrainConfig,
                "object_handover": ObjectHandoverTrainConfig,
                "egg_flip": EggFlipTrainConfig,
                "pick_cube_sim": PickCubeTrainConfig,
                "so101_pick_cube_sim": So101PickCubeTrainConfig,
                "so101_pick_cube_real": So101PickCubeRealTrainConfig,
               }