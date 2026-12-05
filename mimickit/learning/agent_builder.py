import yaml

from util.logger import Logger


def build_agent(agent_file, env, device):
    if agent_file is None or agent_file == "":
        agent_name = "Dummy"
    else:
        agent_config = load_agent_file(agent_file)
        agent_name = agent_config["agent_name"]

    Logger.print("Building {} agent".format(agent_name))

    if agent_name == "Dummy":
        import learning.dummy_agent as dummy_agent
        agent = dummy_agent.DummyAgent(env=env, device=device)
    elif agent_name == "PPO":
        import learning.ppo_agent as ppo_agent
        agent = ppo_agent.PPOAgent(config=agent_config, env=env, device=device)
    elif agent_name == "AMP":
        import learning.amp_agent as amp_agent
        agent = amp_agent.AMPAgent(config=agent_config, env=env, device=device)
    elif agent_name == "ADD":
        import learning.add_agent as add_agent
        agent = add_agent.ADDAgent(config=agent_config, env=env, device=device)
    elif agent_name == "SMP":
        import learning.smp_agent as smp_agent
        agent = smp_agent.SMPAgent(config=agent_config, env=env, device=device)
    elif agent_name in ("MIRA", "SuperMimic"):
        import learning.mira_agent as mira_agent
        agent = mira_agent.MIRAAgent(config=agent_config, env=env, device=device)
    else:
        raise ValueError("Unsupported agent: {}".format(agent_name))

    num_params = agent.calc_num_params()
    Logger.print("Total parameter count: {}".format(num_params))
    return agent


def load_agent_file(file):
    with open(file, "r") as stream:
        return yaml.safe_load(stream)
