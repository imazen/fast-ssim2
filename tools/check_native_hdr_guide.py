#!/usr/bin/env python3
"""Run the native HDR guide's Rust examples against the current library."""
import json
from pathlib import Path
import subprocess


def main():
    metadata = json.loads(subprocess.check_output(
        ["cargo", "metadata", "--format-version=1", "--all-features"], text=True,
    ))
    workspace_members = set(metadata["workspace_members"])
    library_id = next(
        package["id"] for package in metadata["packages"]
        if package["name"] == "fast-ssim2" and package["id"] in workspace_members
    )
    library_node = next(node for node in metadata["resolve"]["nodes"] if node["id"] == library_id)
    extern_names = {library_id: "fast_ssim2"}
    extern_names.update({
        dep["pkg"]: dep["name"] for dep in library_node["deps"]
        if dep["name"] in ("zenpixels", "bytemuck")
    })
    build = subprocess.run(
        ["cargo", "build", "-p", "fast-ssim2", "--all-features", "--message-format=json"],
        check=True, stdout=subprocess.PIPE, text=True,
    )
    libraries = {}
    dependency_dirs = set()
    for line in build.stdout.splitlines():
        message = json.loads(line)
        if message.get("reason") != "compiler-artifact":
            continue
        name = extern_names.get(message["package_id"])
        for filename in message["filenames"]:
            artifact = Path(filename)
            if artifact.suffix in (".rlib", ".rmeta", ".so", ".dylib", ".dll"):
                dependency_dirs.add(artifact.parent)
            if name == message["target"]["name"] and artifact.suffix == ".rlib":
                libraries[name] = artifact
    command = ["rustdoc", "--test", "docs/native-hdr.md", "--edition=2024", "-Dwarnings"]
    for directory in sorted(dependency_dirs):
        command.extend(["-L", f"dependency={directory}"])
    for name in ["fast_ssim2", "zenpixels", "bytemuck"]:
        command.extend(["--extern", f"{name}={libraries[name]}"])
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
