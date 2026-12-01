{
  description = "Snake + Deep Q-Learning dev environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f nixpkgs.legacyPackages.${system});
    in
    {
      devShells = forAllSystems (
        pkgs:
        let
          python = pkgs.python313;
          # Shared libraries that PyPI wheels (numpy, torch, pygame-ce) expect to
          # find on a "normal" Linux system. Not needed on macOS.
          runtimeLibs = with pkgs; [
            stdenv.cc.cc.lib
            zlib
            libGL
            libx11
            libxext
            libxcursor
            libxrandr
            libxi
            libxfixes
            libxkbcommon
            wayland
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              python
              pkgs.uv
            ];

            env = {
              # Use the Nix-provided interpreter rather than letting uv download one.
              UV_PYTHON = "${python}/bin/python";
              UV_PYTHON_DOWNLOADS = "never";
            }
            // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isLinux {
              LD_LIBRARY_PATH = "${pkgs.lib.makeLibraryPath runtimeLibs}:/run/opengl-driver/lib";
            };

            shellHook = ''
              uv sync --quiet
              source .venv/bin/activate
            '';
          };
        }
      );
    };
}
