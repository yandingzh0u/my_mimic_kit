def build_engine(config, num_envs, device, visualize, record_video=False):
    eng_name = config["engine_name"]

    if eng_name == "isaac_lab":
        import engines.isaac_lab_engine as isaac_lab_engine
        return isaac_lab_engine.IsaacLabEngine(
            config, num_envs, device, visualize, record_video=record_video
        )

    raise ValueError("Unsupported engine: {:s} (only 'isaac_lab' is supported)".format(eng_name))
