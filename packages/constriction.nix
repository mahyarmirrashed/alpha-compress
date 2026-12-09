{
  lib,
  buildPythonPackage,
  fetchFromGitHub,
  rustPlatform,

  # dependencies
  numpy,
}:

buildPythonPackage rec {
  pname = "constriction";
  version = "0.5.0";
  pyproject = true;

  src = fetchFromGitHub {
    owner = "bamler-lab";
    repo = "constriction";
    tag = "v${version}";
    hash = "sha256-ncMGTQz4tGBcNvuptWCpYlnrHQrG1ik3qsoC/FeGc0Q=";
  };

  cargoDeps = rustPlatform.fetchCargoVendor {
    inherit pname version src;
    hash = "sha256-gWQS0ceeiAK1ohk1Gz7J+JwU9tR0reohXyfFsa47qQQ=";
  };

  build-system = [
    rustPlatform.cargoSetupHook
    rustPlatform.maturinBuildHook
  ];

  # The Python bindings are behind a cargo feature that is off by default.
  maturinBuildFlags = [
    "--features"
    "pybindings"
  ];

  dependencies = [
    numpy
  ];

  # The Python tests need poetry-managed dev dependencies.
  doCheck = false;

  pythonImportsCheck = [ "constriction" ];

  meta = {
    description = "Entropy coders for research and production in Python and Rust.";
    homepage = "https://bamler-lab.github.io/constriction/";
    changelog = "https://github.com/bamler-lab/constriction/releases/tag/v${version}";
    license = with lib.licenses; [
      mit
      asl20
      boost
    ];
    maintainers = with lib.maintainers; [ mahyarmirrashed ];
  };
}
