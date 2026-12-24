"""Run bounded observation-only model pilots on the Rivetcliff campaign courses.

Same protocol and outputs as ``owb.scripts.redpine_model``; see
docs/rivetcliff-model-pilots.md for the Rivetcliff action/observation adapter.
"""
from owb.env.rivetcliff_campaign import RivetcliffCampaignEnv
from dataclasses import replace
from owb.bench.baselines import privileged_view,perception_view
from owb.bench.baselines.rivetcliff_model import RivetcliffModelPolicy,RivetcliffPrivilegedPolicy,RivetcliffPerceptionPolicy,local_view
from owb.scripts.rivetcliff_campaign import SOURCES
from owb.scripts.rivetcliff_reference import checked_step
from owb.bench.campaign_runner import Course,main

MISSIONS={
 'a':'Recover the navigation core from the depths vault and restore the observatory navigation service.',
 'b':'Restore the depths, surface and sky station outputs and deliver the relief shipment to the designated refuge.',
}

RIVETCLIFF=Course('rivetcliff_campaign',lambda task,seed: RivetcliffCampaignEnv(task,seed,render_enabled=False),
                RivetcliffModelPolicy,MISSIONS,checked_step,
                SOURCES+('owb/bench/baselines/model_policy.py',
                         'owb/bench/baselines/rivetcliff_model.py','owb/scripts/rivetcliff_model.py',
                         'owb/bench/baselines/redpine_model.py','owb/scripts/redpine_model.py',
                         'owb/bench/campaign_runner.py',
                         'owb/bench/baselines/codex_policy.py','owb/bench/baselines/claude_policy.py','owb/sim/construction.py',
                         'owb/render/landscape.py','owb/render/models.py','owb/render/raycast.py'),
                observe=lambda env,obs,events: dict(obs,local_targets=local_view(env)),
                commands=RivetcliffCampaignEnv.commands)
RIVETCLIFF_PRIVILEGED=replace(RIVETCLIFF,policy=RivetcliffPrivilegedPolicy,condition='privileged_state',
    sources=RIVETCLIFF.sources+('owb/bench/baselines/privileged_view.py',),
    observe=lambda env,obs,events: dict(RIVETCLIFF.observe(env,obs,events),privileged=privileged_view.rivetcliff(env,events)))
RIVETCLIFF_PERCEPTION=replace(RIVETCLIFF,policy=RivetcliffPerceptionPolicy,condition='perception_oracle',
    sources=RIVETCLIFF.sources+('owb/bench/baselines/perception_view.py',),
    observe=lambda env,obs,events: dict(RIVETCLIFF.observe(env,obs,events),perceived=perception_view.rivetcliff(env)))

if __name__=='__main__': main(RIVETCLIFF,__doc__,RIVETCLIFF_PRIVILEGED,RIVETCLIFF_PERCEPTION)
