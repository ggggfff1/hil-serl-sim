from .continuous.bc import BCAgent
from .continuous.bc_chunk import BCChunkAgent
from .continuous.flow_matching import FlowMatchingAgent
from .continuous.acfql import ACFQLAgent
from .continuous.sac import SACAgent
from .continuous.sac_hybrid_single import SACAgentHybridSingleArm
from .continuous.sac_hybrid_dual import SACAgentHybridDualArm

agents = {
    "bc": BCAgent,
    "bc_chunk": BCChunkAgent,
    "flow_matching": FlowMatchingAgent,
    "acfql": ACFQLAgent,
    "sac": SACAgent,
    "sac_hybrid_single": SACAgentHybridSingleArm,
    "sac_hybrid_dual": SACAgentHybridDualArm,
}
