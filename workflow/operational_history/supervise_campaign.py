#!/usr/bin/env python3
"""Finish one census, resuming checkpoints after a production-writer guard stop."""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batch-size',type=int,default=100)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    attempt=0;transport_retries=0
    def status(state,**kwargs):
        r={'state':state,'attempt':attempt,'utc':datetime.now(timezone.utc).isoformat(),**kwargs}
        tmp=args.output/'supervisor.tmp';tmp.write_text(json.dumps(r,indent=2)+'\n');tmp.replace(args.output/'supervisor.json')
        print(json.dumps(r),flush=True)
    while True:
        if (args.output/'STOP').exists():status('stopped');return
        attempt+=1;log=args.output/f'attempt-{attempt:03d}.log'
        # Distinct logs across supervisor restarts.
        while log.exists():attempt+=1;log=args.output/f'attempt-{attempt:03d}.log'
        status('running',log=str(log))
        cmd=[sys.executable,str(Path(__file__).with_name('collect_campaign.py')),'--live','--source','main',
             '--output',str(args.output),'--batch-size',str(args.batch_size),'--guard-local-writers']
        with log.open('w') as stream:result=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode==0:status('complete',snapshot=str(args.output/'snapshot'));return
        tail=log.read_text(errors='replace')[-20000:]
        if (args.output/'STOP').exists():status('stopped',log=str(log));return
        if 'production writer active or writer state unverified' in tail:
            status('waiting_for_production_writer',log=str(log));time.sleep(30);continue
        if any(s in tail for s in ('ConnectionError','ConnectionResetError','TimeoutError','[Errno 503]','[Errno 502]')) and transport_retries<3:
            transport_retries+=1;status('retrying_transport',retry=transport_retries,log=str(log));time.sleep(30);continue
        status('failed',returncode=result.returncode,log=str(log));raise SystemExit(result.returncode)

if __name__=='__main__':main()
