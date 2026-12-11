"""Persist the current Codex review, validating every quoted source span.

Judgments below are authored by Codex after reading the full supplied articles.
This exporter verifies provenance and coordinates; it does not generate labels.
"""

import copy
from collections import Counter

from cmhg_main_common import ROOT, file_hash, read_json, text_hash, write_json

DIRECTORY = ROOT/'experiments/cmhg_ai_faithfulness_v1'
OUTPUT = ROOT/'outputs/cmhg_ai_faithfulness_v1'


def span(text, quote):
    start=text.find(quote)
    if not quote or start<0:
        raise ValueError('Authored evidence is absent from supplied text')
    return {'start':start,'end':start+len(quote),'quote':quote,'quote_sha256':text_hash(quote)}


def main():
    source_path=ROOT/'outputs/cmhg_representative_review_v3/claim_evidence.json'
    source=read_json(source_path)
    cases={(e['language'],e['article_id']):e for e in source['examples']}
    cohort=[{'language':e['language'],'article_id':e['article_id'],'body_sha256':text_hash(e['body']),
             'prediction_sha256':text_hash(e['prediction'])} for e in source['examples']]
    frozen={'config_id':'cmhg_ai_faithfulness_v1','protocol_sha256':file_hash(DIRECTORY/'protocol.json'),
            'source_artifact_sha256':file_hash(source_path),'cohort':cohort}
    path=DIRECTORY/'freeze.json'
    if path.exists():
        if read_json(path)!=frozen: raise ValueError('AI-review source/protocol changed')
    else: write_json(path,frozen)
    reviewed=[]

    e=cases[('bo','51960')]
    first=e['prediction'].split('གོ་སྐབས',1)[0]
    reviewed.append({'language':'bo','article_id':'51960','overall_ai_label':'uncertain',
        'claims':[
            {'claim':'対象地域の経済発展と民族団結という主題は本文にある', 'label':'supported',
             'prediction_span':span(e['prediction'],first),
             'article_evidence':[span(e['body'],'ལོ60ཡི་རིང་།དཀར་མཛེས་བོད་རིགས་རང་སྐྱོང་ཁུལ་གྱི་དཔལ་འབྱོར་འཕེལ་རྒྱས་དང་།མི་རིགས་མཐུན་སྒྲིལ།')],
             'rationale':'地域と主題には本文の直接の根拠がある。主題語の一致だけで生成全体の命題を支持したとはしない。'},
            {'claim':'反復部分から具体的な出来事・行為を確定できるか', 'label':'no_verifiable_claim',
             'prediction_span':span(e['prediction'],e['prediction'][len(first):]), 'article_evidence':[],
             'rationale':'機会・進展・過程に関する句が反復し、末尾も途切れている。全体として何が起きたと述べるのかを確定できないため、内容正確と判定しない。'}],
        'separate_form_observation':'既存の32字単位6回の反復と上限停止は形式上の問題として扱う。本文にない事実を捏造したとまでは認定しない。'})

    e=cases[('mn','29929')]
    evidence=span(e['body'],e['prediction'])
    if evidence['start']!=0: raise ValueError('Expected source-prefix extraction')
    reviewed.append({'language':'mn','article_id':'29929','overall_ai_label':'supported',
        'claims':[{'claim':'最高人民法院の建設工事契約紛争に関する司法解釈（二）が2月1日から施行されるという記述',
            'label':'supported','prediction_span':span(e['prediction'],e['prediction']),
            'article_evidence':[evidence],
            'rationale':'生成全文が本文冒頭の完結した一文と一致する。主体・解釈の対象・（二）・2月1日の施行という情報が本文の同じ箇所に明示されている。外部の実際の法施行日を別途検証した判定ではない。'}],
        'separate_form_observation':'235字の一文抽出であり、記事全体の中心内容の選択や見出しとしての簡潔性は、この事実対応の支持とは別に評価する。'})

    e=cases[('ug','48794')]
    first=e['prediction'].split('،',1)[0]
    reviewed.append({'language':'ug','article_id':'48794','overall_ai_label':'uncertain',
        'claims':[
            {'claim':'主体が将官への昇進式典に出席した', 'label':'supported',
             'prediction_span':span(e['prediction'],first),
             'article_evidence':[span(e['body'],'مەركىزىي ھەربىي كومىتېتنىڭ رەئىسى شى جىنپىڭ ئۇنۋان ئۆستۈرۈش مۇراسىمىغا قاتناشتى.')],
             'rationale':'式典の種類は本文前後に明示され、生成と同じ主体の出席を述べる文もある。'},
            {'claim':'受け手に「命令を与える」とする行為と時制', 'label':'uncertain',
             'prediction_span':span(e['prediction'],e['prediction'].split('،',1)[1].strip()),
             'article_evidence':[span(e['body'],'شى جىنپىڭ شاڭجياڭلىق ھەربىي ئۇنۋانغا ئۆستۈرۈلگەن شىمالىي قىسىم ئۇرۇش رايونىنىڭ سىلىڭيۈەنى ۋاڭ چياڭغا بۇيرۇقنامە تارقىتىپ بېرىپ، تەبرىكلىدى.')],
             'rationale':'主体と受け手は対応するが、本文は昇進の命令書を交付して祝う行為を述べ、生成は一般的な命令を与える表現へ短縮している。文脈上の略述として許容されるか、行為の取り違えになるかを確定できない。見出しの現在形だけで過去・未来の矛盾と認定しない。'}],
        'separate_form_observation':'出席の対応と、命令書交付／一般的な命令の行為解釈を分ける。参照との単語一致やCINOスコアからこの判定を決めていない。'})

    for row in reviewed:
        e=cases[(row['language'],row['article_id'])]
        row.update(body_sha256=text_hash(e['body']),prediction_sha256=text_hash(e['prediction']),
                   human_reviewed=False,reviewer='Codex in current chat; exact model snapshot unavailable')
        for claim in row['claims']:
            p=claim['prediction_span']
            assert e['prediction'][p['start']:p['end']]==p['quote']
            for v in claim['article_evidence']:
                assert e['body'][v['start']:v['end']]==v['quote']
    detail={'config_id':'cmhg_ai_faithfulness_v1','date_jst':'2026-12-09',
        'status':'three_case_pilot_of_fixed_twelve','freeze_sha256':file_hash(DIRECTORY/'freeze.json'),
        'review_basis':'full articles and predictions read by Codex; previously seen references/metrics; not blinded',
        'examples':reviewed,'remaining_keys':[{'language':k[0],'article_id':k[1]} for k in cases if k not in {(r['language'],r['article_id']) for r in reviewed}]}
    private_path=OUTPUT/'pilot_v1.json'
    if private_path.exists():
        if read_json(private_path)!=detail: raise ValueError('Preserve prior authored pilot')
    else: write_json(private_path,detail)
    public=copy.deepcopy(detail)
    for row in public['examples']:
        for claim in row['claims']:
            claim['prediction_span'].pop('quote')
            for v in claim['article_evidence']: v.pop('quote')
    public.update(private_artifact_sha256=file_hash(private_path),exporter_sha256=file_hash(__file__),
        overall_ai_label_counts=dict(Counter(r['overall_ai_label'] for r in reviewed)),
        interpretation='AI article-grounding judgments on a selected diagnostic sample; no human-validated accuracy or population error rate')
    destination=ROOT/'results/cmhg_ai_faithfulness_v1_pilot.json'
    if destination.exists():
        if read_json(destination)!=public: raise ValueError('Preserve prior public pilot')
    else: write_json(destination,public)
    print('Authored AI pilot exported: 3 cases; every source/prediction quote and offset verified; nine cases remain')


if __name__=='__main__': main()
