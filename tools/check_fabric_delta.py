"""Exercise actual versioned remote object updates, including rejection paths."""
import argparse
import asyncio
import json

from benchmark_fabric import Endpoint, checksum, require


async def exercise(ep, device):
    size = 1 << 20
    expected = bytearray(size)
    await ep.write(f"slots {size} 79 {device}")
    await ep.line("ready", 1)
    await ep.write("key")
    obj, gen, version, crc = map(int, await ep.line("key", 4))
    require(obj == 2 and gen > 0 and version == 1 and crc == checksum(expected), "initial value")
    records = []
    for index, (offset, length) in enumerate(((0, 4), (8192, 4096), (size-131072, 131072))):
        patch = bytes([41+index])*length
        prefix = f"patch {obj} {gen} {version} {crc} {offset} {length} "
        command = prefix+str(checksum(patch))
        await ep.write(prefix+str(checksum(patch)^1), patch)
        await ep.line("corrupt", 0)
        await ep.write(command, patch)
        v, c, up, down = map(int, await ep.line("patched", 4))
        expected[offset:offset+length] = patch
        require((v,c,up,down)==(version+1,checksum(expected),length*device,size*device),
                "patch value or traffic")
        await ep.write(command, patch)
        await ep.line("stale", 0)
        await ep.write("key")
        require(list(map(int, await ep.line("key",4))) == [obj, gen, v, c], "rejection mutated data")
        records.append(dict(offset=offset, version=v, committed_payload=length, h2d=up,
                            diagnostic_d2h=down, rejected_payload=length*2,
                            checksum=c, stale_rejected=True, corrupt_rejected=True))
        version, crc = v, c
    return dict(device=device, extent=size, records=records)


async def run(command):
    async with Endpoint(command) as ep:
        return [await exercise(ep, m) for m in range(1+ep.meta["gpu"])]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trusted",action="store_true",required=True)
    parser.add_argument("--worker",required=True)
    print(json.dumps(asyncio.run(run(parser.parse_args().worker)), indent=2))
