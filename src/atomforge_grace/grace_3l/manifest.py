from atomforge_core.registry.model_manifest import ModelManifest

manifest = ModelManifest(
    kind="grace-3l",
    model_spec="atomforge_grace.grace_3l.spec:GRACE3L",
    executor_cls="atomforge_grace.executor:GRACEExecutor",
    supported_properties="atomforge_grace.grace_3l.definitions:SupportedProperties",
    environment_factory_cls="atomforge_grace.environment:GRACEEnvironmentFactory",
    metadata="atomforge_grace.grace_3l.definitions:Metadata",
    resource_capabilities="atomforge_grace.grace_3l.definitions:ResourceCapabilities_",
    distribution=["atomforge_grace"],
    probe="atomforge_grace.probe:tensorflow_probe",
    variant_info="atomforge_grace.models:variant_info",
)
