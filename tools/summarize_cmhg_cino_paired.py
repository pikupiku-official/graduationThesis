"""Compare complete CINO-BERTScore files on identical article keys."""

import json
import math

from cmhg_main_common import ROOT, file_hash, json_hash, mean_ci, read_json, write_json
from run_cmhg_cino_bertscore import DIRECTORY, RUN


def main():
    spec=read_json(DIRECTORY/'protocol.json')
    frozen=read_json(DIRECTORY/'freeze.json')
    for name,digest in frozen['code_sha256'].items():
        if file_hash(ROOT/name)!=digest: raise ValueError('Frozen CINO code changed')
    rows={};reports={}
    for condition in ['before','after']:
        report=read_json(ROOT/'results'/f'cmhg_cino_bertscore_v1_{condition}.json')
        path=RUN/condition/'scores.jsonl'
        manifest=read_json(RUN/condition/'manifest.json')
        if (report['metric_freeze_sha256']!=file_hash(DIRECTORY/'freeze.json')
                or report['score_file_sha256']!=file_hash(path) or json_hash(manifest)!=report['identity']):
            raise ValueError('Metric run changed')
        values={}
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                if not line.endswith('\n'): raise ValueError('Incomplete metric line')
                row=json.loads(line);key=(row['language'],row['article_id'])
                if key in values or row['identity']!=report['identity'] or not all(math.isfinite(row[x]) for x in ['P','R','F1']):
                    raise ValueError('Invalid metric records')
                values[key]=row
        if len(values)!=1500 or any(sum(k[0]==lang for k in values)!=500 for lang in ['bo','mn','ug']):
            raise ValueError('Incomplete CINO condition')
        rows[condition]=values;reports[condition]=report
    if (set(rows['before'])!=set(rows['after'])
            or reports['before']['source']['source_identity']!=reports['after']['source']['source_identity']):
        raise ValueError('Paired source identities or cohort keys differ')
    for key in rows['before']:
        if rows['before'][key]['reference_sha256']!=rows['after'][key]['reference_sha256']:
            raise ValueError('Paired references differ')
    result={'config_id':spec['config_id'],'metric_freeze_sha256':file_hash(DIRECTORY/'freeze.json'),
        'source_reports_sha256':{c:file_hash(ROOT/'results'/f'cmhg_cino_bertscore_v1_{c}.json') for c in reports},
        'comparison':'after minus before on the same article; contextual reference similarity, not factual accuracy',
        'languages':{}}
    for lang in ['bo','mn','ug']:
        keys=sorted(k for k in rows['before'] if k[0]==lang)
        result['languages'][lang]={'n':len(keys),**{metric:mean_ci(
            [rows['after'][k][metric]-rows['before'][k][metric] for k in keys],
            spec['bootstrap']['seed'],spec['bootstrap']['resamples']) for metric in ['P','R','F1']}}
    path=ROOT/'results/cmhg_cino_bertscore_v1_paired.json'
    if path.exists():
        if read_json(path)!=result: raise ValueError('Existing paired metric report differs')
    else: write_json(path,result)
    print('Complete paired CINO-BERTScore comparison exported')


if __name__=='__main__': main()
