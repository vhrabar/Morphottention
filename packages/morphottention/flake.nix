{
  description = "Flake for the Morphottention CUDA kernel";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels";

    kernelkit = {
      url = "https://files.pythonhosted.org/packages/source/k/kernelkit-pytorch/kernelkit_pytorch-0.0.2.tar.gz";
      flake = false;
    };
  };

  outputs =
    {
      self,
      kernel-builder,
      kernelkit,
    }:
    let
      inherit (kernel-builder.inputs) nixpkgs;

      # This directory plus the KernelKit headers, which build.toml lists under csrc/third_party.
      sourceFor =
        system:
        let
          merged = nixpkgs.legacyPackages.${system}.runCommand "morphottention-source" { } ''
            cp -r ${./.} $out
            chmod -R u+w $out
            mkdir -p $out/csrc/third_party
            cp -r ${kernelkit}/include/kernelkit $out/csrc/third_party/
          '';
        in
        # kernel-builder needs a path, not a derivation. Reading a file first makes Nix build it.
        builtins.seq (builtins.readFile "${merged}/build.toml") (
          /. + builtins.unsafeDiscardStringContext "${merged}"
        );

      outputsFor =
        system:
        kernel-builder.lib.genKernelFlakeOutputs {
          inherit self;
          path = sourceFor system;
        };
      forSystems = nixpkgs.lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
      ];
    in
    {
      packages = forSystems (system: (outputsFor system).packages.${system});
      devShells = forSystems (system: (outputsFor system).devShells.${system});
    };
}
