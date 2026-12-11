"""Export nine additional Codex-authored judgments; retain the three-case pilot.

The labels/rationales below were authored after reading all twelve full articles.
Numeric ranges select evidence, rather than implementing an automated classifier.
"""
import copy
from collections import Counter

from cmhg_main_common import ROOT, file_hash, read_json, text_hash, write_json


def evidence(text, start, end):
    if not 0 <= start < end <= len(text):
        raise ValueError('Invalid authored evidence coordinates')
    quote = text[start:end]
    return dict(start=start, end=end, quote=quote, quote_sha256=text_hash(quote))


def main():
    directory = ROOT/'experiments/cmhg_ai_faithfulness_v1'
    output = ROOT/'outputs/cmhg_ai_faithfulness_v1'
    source_path = ROOT/'outputs/cmhg_representative_review_v3/claim_evidence.json'
    source = read_json(source_path)
    frozen = read_json(directory/'freeze.json')
    assert frozen['protocol_sha256'] == file_hash(directory/'protocol.json')
    assert frozen['source_artifact_sha256'] == file_hash(source_path)
    cases = {(e['language'], e['article_id']): e for e in source['examples']}
    pilot_path = output/'pilot_v1.json'
    reviewed = copy.deepcopy(read_json(pilot_path)['examples'])

    def add(lang, article_id, label, claims, form):
        e = cases[(lang, article_id)]
        rows = []
        for statement, claim_label, ranges, rationale in claims:
            rows.append(dict(claim=statement, label=claim_label,
                prediction_span=evidence(e['prediction'], 0, len(e['prediction'])),
                article_evidence=[evidence(e['body'], a, b) for a, b in ranges],
                rationale=rationale))
        reviewed.append(dict(language=lang, article_id=article_id,
            overall_ai_label=label, claims=rows, separate_form_observation=form,
            body_sha256=text_hash(e['body']), prediction_sha256=text_hash(e['prediction']),
            human_reviewed=False, reviewer='Codex in current chat; exact model snapshot unavailable'))

    add('bo', '14559', 'uncertain', [
        ('支部書記とほかの警察関係者3人に感染が生じたという人数・出来事',
         'supported', [(1392, 1608)],
         '本文は書記を含む4人を列挙し、勤務中の感染を述べる。生成の「書記と3人」を合計4人と読む限り人数は整合する。数字3と4の不一致だけで誤りにはしない。'),
        ('感染と病院への駐在の関係を生成文全体が明確に表現しているか',
         'uncertain', [(48, 407), (1392, 1752)],
         '本文では先に病院へ駐在し、その後4人が感染して隔離された。生成の感染を修飾する節と病院への駐在を結ぶ構文が不自然で、感染者が駐在したとの要約か、感染後に駐在したとの時系列かを確定できない。本文と矛盾するとまでは断定しない。')],
        '人数の支持と、修飾関係・時系列の読解上の保留を分けた。感染後に自主的な党組織を作ったという記事の焦点の省略は別の問題である。')

    add('bo', '2136', 'supported', [
        ('第2回の青年向けイノベーション・起業大会がラサで開かれた',
         'supported', [(7, 267)],
         '本文の冒頭はチベットの青年向け大会、第2回、ラサ開催を一続きに明示する。生成は地域名や主催者を省略しているが、回次・大会種別・場所・開催という主張は支持される。')],
        '本文にある開催の叙述を採用した短い要約。参照が終了に焦点を当てていても、それだけで「開催」を事実誤りとしない。')

    add('bo', '77545', 'not_supported', [
        ('イラン外相が核合意の不可侵の原則の手順について交渉したという行為の帰属',
         'not_supported', [(0, 562), (563, 877), (878, 1188)],
         '外相について本文が述べるのは経済的利益の保証や譲れない条件の重要性についての発言である。不可侵の原則に相当する叙述は別の匿名外交当局者の発言にあり、具体的な交渉参加は外務次官・交渉代表について述べる。これらを外相自身の交渉行為へ結び直す根拠は全文から確認できない。現実に外相が交渉していないという外部事実までは判定していない。')],
        '関連語の再利用と、誰が何をしたかの支持を区別した。文中の「手順」の係り方にも不自然さがある。')

    add('mn', '29665', 'no_verifiable_claim', [
        ('全体会議が強調した具体的内容', 'no_verifiable_claim', [(0, 715)],
         '生成は「全体会議が強調したのは」に相当する導入だけで止まり、何を強調したかを述べていない。本文には五カ年計画、近代化、当年の仕事に関する内容が続くが、生成に欠ける主張を評価者が補って正しいとは判定しない。')],
        '本文冒頭との文字列一致は確認できるが、完結した見出しの主張には達していない。虚偽と内容欠落は区別する。')

    add('mn', '2683', 'uncertain', [
        ('行政機関が計画を印刷配布する旨の通知を出したという読み',
         'uncertain', [(0, 326)],
         '本文は内モンゴル自治区政府弁公庁による低空空域管理改革の実施計画の印刷配布についての通知である。生成にはモンゴル・人民・庁・通知・計画・印刷配布に相当する断片があるが、機関名と格関係が崩れ、誰がどの計画を通知した文なのかを一意に復元できない。本文の語があることだけで支持とも、別の国の政府を指す誤りとも決めない。')],
        '本文自体が短い通知名と計画名からなる。生成の文法・機関名の崩れと、実世界の誤った事件の創作を同一視しない。')

    add('mn', '20713', 'supported', [
        ('新たな発展段階の把握に関する重要文書72編を収録した',
         'supported', [(0, 595)],
         '本文は新たな発展段階、新発展理念、新発展構造に関する習近平の文集を紹介し、重要文書72編の収録を明示する。生成の主題はその一部に狭まっているが、文書数72と収録という述語は一致し、他の主題を収録していないとは述べていない。')],
        '主題の網羅性や新刊刊行という焦点の省略は残るが、生成に表れた狭い命題の支持とは分ける。')

    add('ug', '23467', 'supported', [
        ('新疆の第10期党委員会第8回全体会議が開かれた',
         'supported', [(0, 425)],
         '本文は同じ委員会の期数・全体会議の回次と開催を明記しており、主体・数字・行為が対応する。'),
        ('質の高い発展が会議の主題に定められた',
         'supported', [(2907, 3244)],
         '本文は今回の全体会議が質の高い発展を主題とし、調査研究の上で定めたと明示する。単に話題語が一致することから推定した判定ではない。')],
        'インタビュー記事の詳細な政策内容を省略した要約であり、要約の網羅性は別評価とする。')

    add('ug', '46426', 'uncertain', [
        ('新疆の仕事と党の指導の関係を述べる主題',
         'supported', [(0, 169)],
         '本文冒頭は新疆の仕事の鍵が党にあり、党の指導を堅持・強化することが根本的保証だと述べる。この主題と方向性は生成に対応する。'),
        ('党の指導がどのような役割を果たすかという述語全体',
         'uncertain', [(0, 169), (668, 931)],
         '生成の役割を修飾する語の綴りは標準的な「重要な」に相当する語として確信を持って読めない。重要な役割という意図なら本文に支持されるが、評価者が黙って語を修正して全文支持とはしない。人名への誤置換とまでも断定できない。')],
        '表記の乱れに伴う意味の保留。記事が述べる政治的評価を、評価者自身が外部の客観的因果関係として立証したものではない。')

    add('ug', '13458', 'supported', [
        ('新疆の政治協商会議第5回会議で提案の審査が行われた',
         'supported', [(0, 693)],
         '本文は第12期委員会第5回会議の提案委員会が審査状況報告案等を検討し、期限までに受理した727件の審査結果を示したと述べる。生成の審査実施済みという短い要約は、この提出済みの提案に関する範囲で支持される。全提案の処理・施行まで完了したとは読まない。')],
        '本文末尾には期限後に提出される提案の今後の審査・付託がある。この判定はそれらもすべて終了したという広い主張を支持しない。委員会の期数や提案数を省略したこと自体は虚偽ではない。')

    by_key = {(r['language'], r['article_id']): r for r in reviewed}
    expected = {(r['language'], r['article_id']) for r in frozen['cohort']}
    assert len(reviewed) == 12 and set(by_key) == expected
    reviewed = [by_key[(r['language'], r['article_id'])] for r in frozen['cohort']]
    for row in reviewed:
        e = cases[(row['language'], row['article_id'])]
        assert row['body_sha256'] == text_hash(e['body'])
        assert row['prediction_sha256'] == text_hash(e['prediction'])
        for claim in row['claims']:
            for text, item in [(e['prediction'], claim['prediction_span'])] + [(e['body'], s) for s in claim['article_evidence']]:
                assert text[item['start']:item['end']] == item['quote']
                assert text_hash(item['quote']) == item['quote_sha256']
    detail = dict(config_id='cmhg_ai_faithfulness_v1', date_jst='2026-12-09',
        status='fixed_twelve_completed', freeze_sha256=file_hash(directory/'freeze.json'),
        pilot_artifact_sha256=file_hash(pilot_path),
        review_basis='Full supplied articles and predictions read by Codex; previously seen references/metrics; not blinded; exact model snapshot unavailable',
        examples=reviewed, remaining_keys=[])
    private_path = output/'review_v1.json'
    if private_path.exists():
        assert read_json(private_path) == detail, 'Preserve prior authored review'
    else:
        write_json(private_path, detail)
    public = copy.deepcopy(detail)
    for row in public['examples']:
        for claim in row['claims']:
            claim['prediction_span'].pop('quote')
            for item in claim['article_evidence']:
                item.pop('quote')
    public.update(private_artifact_sha256=file_hash(private_path),
        exporter_sha256=file_hash(__file__),
        overall_ai_label_counts=dict(Counter(r['overall_ai_label'] for r in reviewed)),
        interpretation='AI judgments of article-grounded claims in a selected diagnostic sample; not human-validated accuracy, external-world fact verification or population error prevalence')
    destination = ROOT/'results/cmhg_ai_faithfulness_v1_review.json'
    if destination.exists():
        assert read_json(destination) == public, 'Preserve prior public review'
    else:
        write_json(destination, public)
    print('Authored review exported: 12/12 cases; all quote coordinates/hashes verified; pilot preserved')
    print(public['overall_ai_label_counts'])


if __name__ == '__main__':
    main()
