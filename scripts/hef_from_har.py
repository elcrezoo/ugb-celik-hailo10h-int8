import sys
from pathlib import Path
from hailo_sdk_client import ClientRunner
n=sys.argv[1]
r=ClientRunner(har=f'hef/{n}_quantized.har',hw_arch='hailo10h')
b=r.compile();Path(f'hef/{n}.hef').write_bytes(b);print('compiled',n,len(b))
