Feature: Train and register a model
  As an ML practitioner
  I want a reproducible training run
  So that only quality-gated models reach the registry

  Scenario: A training run registers a quality-gated model
    Given a training configuration with 1000 samples
    When I train the model
    Then the held-out F1 is at least 0.80
    And a versioned artifact with a model card exists

  Scenario: A tampered artifact is refused at load time
    Given a registered model artifact
    When the metrics file is modified after registration
    Then loading the latest model fails with a checksum error
