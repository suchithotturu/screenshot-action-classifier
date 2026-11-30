"""Write a prototype-development report from measured results and frozen provenance."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from classifier.data import save_json
from classifier.features import ROOT, VERSION, NUMERIC, extract
from classifier.labels import CLASSES, NAMES
from classifier.learning import load_model

A, B = 'A_team_only', 'B_team_plus_public'
NAMES_EXPERIMENT = {A: 'A: team specialist', B: 'B: broader training'}


def write_csv(path, rows):
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def build(study, output):
    study, output = Path(study), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    read = lambda name: json.loads((study/name).read_text())
    manifest, protocol, selection = read('manifest.json'), read('protocol.json'), read('selection.json')
    result, verification, audit = read('results.json'), read('verification.json'), read('extension-audit.json')
    scores, rows = result['scores'], manifest['rows']
    old = verification['previous_B_on_same_evaluation']
    team = [r for r in rows if r['source'] == 'team']
    additions = [r for r in rows if r.get('cohort') == 'reviewed_expansion']
    dev = [r for r in team if r['partition'] == 'development']
    aliases = {r['id']: f'image_{i+1:04d}' for i,r in enumerate(rows)}
    groups = {g:f'group_{i+1:04d}' for i,g in enumerate(sorted({r['group'] for r in rows}))}
    lines = []
    def add(*paragraphs):
        for paragraph in paragraphs:
            lines.extend([paragraph, ''])
    def table(headers, records):
        lines.extend(['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---']*len(headers)) + '|',
                      *['| ' + ' | '.join(str(c) for c in record) + ' |' for record in records], ''])
    add('# Building a useful screenshot classifier', 'Experiment report · November 30, 2026 · Reviewed-public expansion')
    add('## 1. Purpose and practical outcome',
        'A screenshot preserves something worth revisiting, but a camera roll gives little help finding it later. The prototype groups saved screenshots into eight useful categories that approximate possible intention. A product page can support comparing or buying later; a receipt can support keeping a record. We evaluate the supplied category, rather than claiming to infer a person’s private intention.',
        'The project goal is a working, understandable local classifier. A and B are two training strategies used to develop that prototype: a specialist trained on team examples and a broader model trained on team plus compatible public examples. Public-versus-private data is not the product objective.')
    table(['Strategy','Training images','Team accuracy','Mixed accuracy','Mixed macro-F1'], [
        [NAMES_EXPERIMENT[n], selection['experiments'][n]['metadata']['team_training_n']+selection['experiments'][n]['metadata']['public_training_n'],
         f"{scores[n]['team_test']['accuracy']:.1%}",f"{scores[n]['combined_diagnostic']['accuracy']:.1%}",f"{scores[n]['combined_diagnostic']['macro_f1']:.3f}"] for n in [A,B]])
    add('**Finding:** expanded B covers the tested mixture better than A, while A remains stronger on team screenshots. Relative to the previous B, the new B improves on the newly reserved shopping/social examples but regresses on the original evaluation collection. This is a coverage tradeoff, rather than a uniform improvement.',
        '**Application decision:** this new branch deploys the expanded B in line with the user’s broader-coverage prototype goal. Its gain on newly covered public styles and on the expanded mixture comes with regressions on the original collection. This is an explicit post-evaluation tradeoff, not the validation winner or proof of universal generalization. The previous B is retained as a runnable comparison; main and the previous branch are unchanged.')
    add('## 2. Eight categories as intention approximations')
    purposes={'chat':'Revisit a conversation','social_meme':'Revisit or share social/entertainment content','map_place':'Remember a place or recommendation','shopping_product':'Compare a product or offer later','article_reading':'Read or reference information','receipt_confirmation':'Keep proof or confirmation','app_screen':'Keep an application state or controls','other':'Keep content outside the specific categories'}
    table(['Target ID','Displayed category','Possible use, not an owner-intent label'], [[k,NAMES[k],purposes[k]] for k in CLASSES])
    add('Each screenshot receives one category. Mixed-content screenshots can be ambiguous. Miscellaneous is a learned category; processing errors are reported separately. There is no screenshot-versus-photo gate, owner-purpose head, action-routing rule, or extra annotation-model decision during classification.')
    add('## 3. Data engineering and sources')
    table(['Data portion','Incoming','Unique used in study','Training role','Evaluation role'],[
        ['Team category folders',374,364,'303 development images','61 internal-test images'],
        ['Original MASC/Enrico selection',598,578,'413 public supplements','83 eligible public test images; other historical reservations retained'],
        ['Approved expansion',80,80,'60 public supplements','20 newly reserved public images'],
        ['Total',1052,len(rows),'A: 303; B: 776','61 team + 103 public = 164 evaluated images']])
    add('The team folders supply labels for all eight classes. Raw is excluded. The original 598 public records consist of 540 MASC and 58 Enrico examples. Thirty duplicates were excluded during original preparation: ten team copies and twenty public copies. The remaining 942 original records were retained byte-for-byte as manifest records in this extension.',
        'The original public mappings remain Chat → Messages, Map → Places, Setting → App screens, and Enrico news → Reading. The 80 added images comprise 69 MASC and 11 Enrico screenshots. They were visually shortlisted by the assistant and approved by the user as two 40-image batches. This batch approval is not an independent multi-annotator annotation study.',
        'The added targets are image-specific reviewed labels. For example, a MASC List screen can show shopping results or social posts. We retain List as the original source label and record the approved category separately. We do not map every List, Home, Profile, or MediaPlayer screen to one target.',
        'Public images become additional labeled training rows. We do not compare a team screenshot to a public screenshot to obtain its answer. Public hierarchy text was useful for candidate discovery; classifier OCR is extracted from image pixels. Source names, apps, filenames, and labels never enter the feature matrix.',
        'No Qwen labels or corrections enter this run. There were no annotation-model API calls, no synthetic screenshots, and no CORD, Flowers, or Screen2Words examples. The public interfaces are older Android UIs, which limits their style match to current team screenshots.',
        '[MASC authors and release](https://github.com/Ali-Aahmed/MASC-Dataset) · [Enrico authors and data](https://github.com/luileito/enrico) · [Frozen reviewed inventory](../../research/reviewed_public.csv)')
    table(['Public source / cohort','Training','Reserved reviewed test'],[[source,sum(r['source']==source and r['partition']=='supplement' for r in additions),sum(r['source']==source and r['historical_partition']=='test_public' for r in additions)]for source in ['masc','enrico']])
    add('## 4. Cleaning, grouping, and frozen allocations',
        'The existing duplicate rule compares byte hashes and decoded RGB-pixel hashes, then conservative near duplicates: aspect ratio within 3%, 64-bit difference-hash distance at most four, and 8×8 RGB mean absolute difference at most seven. All 80 additions passed comparisons against every existing study image and against one another under this rule. This heuristic cannot guarantee removal of all semantically repeated captures.',
        'Existing rows, labels, group IDs, partitions, and cross-validation folds were copied without re-running the team splitter. The extension rejects duplicate IDs/images, mixed train/test assignments for one added app, collisions with reserved groups, and new evaluation apps already present in known original fitting groups.',
        'Before fitting, whole app identities were allocated to exactly ten product and ten social test images. Eligible evaluation apps were absent from known original fitting groups. With seed 513, a deterministic subset search matched those category counts while favoring more distinct app identities. The resulting twenty evaluation images represent twenty app identities. No model scores entered allocation. All images from each added app stay on the same side; the remaining sixty images use 33 app identities across the two categories.',
        'App identity is obtained from MASC activity metadata, or for some Enrico images from the dominant resource-ID package prefix. The latter is an inference recorded in the inventory. The guard provides separation for known metadata; it does not establish complete app separation from the team data. All 61 team test images lack app-family tags.')
    table(['Added category','Approved','Training','Reserved public test'],[[NAMES[k],sum(r['label']==k for r in additions),sum(r['label']==k and r['partition']=='supplement'for r in additions),sum(r['label']==k and r['historical_partition']=='test_public'for r in additions)]for k in ['shopping_product','social_meme']])
    add('## 5. Training and evaluation data by category')
    table(['Category','Team development','Public training','Team test','Public test'],[
        [NAMES[k],sum(r['label']==k for r in dev),sum(r['label']==k and r['partition']=='supplement'for r in rows),
         int(scores[A]['team_test']['per_class'][k]['support']),int(scores[A]['public_test']['per_class'][k]['support'])]for k in CLASSES])
    add('The public training pool now has 473 images and covers six categories. Receipts and miscellaneous continue to rely on team training examples. The public pool is not equal-count balanced. The existing class-loss weighting handles imbalance across the combined training set.')
    table(['Fold','Team fit','Team validation','Public additions in B'],[[fold+1,sum(r['fold']!=fold for r in dev),sum(r['fold']==fold for r in dev),selection['experiments'][B]['winner']['public_rows_by_fold'][fold]]for fold in range(3)])
    add('The 303 development images support model selection. The 61 team test images do not select configurations. Sixty previously exposed team images remain in development. Three grouped validation folds retain their original memberships. Public rows linked to a fold’s validation groups are excluded from fitting that fold.',
        'The original collection was inspected and its holdout scored in previous runs. Accordingly, this remains an internal repeated-use evaluation. The new twenty public test images were reserved before this run’s training, but came from an inspected and user-approved candidate collection. They are not an independently collected team screenshot test.')
    add('## 6. Features and the data representation')
    table(['Block','Construction / width'],[
        ['Words','OCR word unigram/bigram TF-IDF; min_df=2; up to 3,000 dimensions'],
        ['Characters','OCR character-boundary 3–5-gram TF-IDF; min_df=2; up to 1,500 dimensions'],
        ['CLIP image vector','Frozen ViT-B/32 image encoder; 512 normalized values'],
        ['Numeric','15 measurements; training-standardized, then normalized as a block']])
    add('The numeric measurements are: ' + ', '.join(NUMERIC) + '.',
        'RapidOCR reads image pixels locally on CPU. CLIP uses the existing checksum-verified quantized ONNX encoder with aspect-preserving padding to 224×224. We do not fine-tune CLIP or classify by similarity to CLIP text prompts. The supervised head learns category weights on the concatenated numerical vector.',
        'Vocabulary, inverse-document frequency, and numeric scaling are fitted inside each training fold. Validation/test images cannot add vocabulary or change scaling. At inference, the saved transforms and supervised classifier are reused.')
    example=next(r for r in additions if r['label']=='shopping_product'and r['partition']=='supplement')
    feature=extract(Path(example['path']).read_bytes(),ROOT/'data/features')
    bundle=load_model(study/'models'/B/'classifier.joblib')
    vec=bundle['transform'].transform([feature]).toarray()[0]
    nonzero=[(name,float(v))for name,v in zip(bundle['transform'].names,vec)if name.startswith('word:')and v!=0][:4]
    add('### Worked public training record',
        f"Review record `{example['review_id']}`: source `{example['source']}`, original UI label `{example['source_label']}`, approved target `{example['label']}`, partition `supplement`. Source and label fields remain metadata/target, not X columns.",
        f"OCR excerpt: `{feature['ocr']['text'][:110].replace(chr(10),' ')}`. CLIP excerpt: `"+', '.join(f'{v:.4f}'for v in feature['embedding'][:3])+f"`. The expanded B transform produces {len(bundle['transform'].names):,} columns.",
        'Example weighted TF-IDF entries: ' + '; '.join(f'`{name} = {value:.4f}`'for name,value in nonzero) + '.',
        'These are actual values from a training example, used to explain representation rather than demonstrate test accuracy.')
    add('## 7. Algorithms and configuration selection',
        'Logistic regression uses regularized multiclass log loss. Linear SVM uses one-versus-rest squared hinge loss. Both learn linear class scores from the engineered representation. A majority-class predictor provides a simple reference. SVM scores are not presented as calibrated probabilities.',
        'Both A and B run the same prespecified search: five feature conditions; logistic regression and linear SVM; C ∈ {0.1, 1, 10}; fused word weights ∈ {0.5, 1, 2}. Character weight is half the word weight; numeric weight is 0.25. This gives 66 configurations per strategy, each fitted over the same three team folds. The two selected configurations are each refitted once: 398 total fits. Convergence warnings are treated as errors.',
        'Public base loss weight sums to half the team training count. Class balancing is then applied and total loss weight normalized to the team count. Thus the weighting rule stays fixed while individual weights adapt to the expanded class counts. Public examples can also change the learned vocabulary.',
        'Select by mean fold macro-F1, then smaller fold variation, fewer columns, and fixed candidate order. This chooses configurations before any reserved evaluation. No additional search was run after inspecting this run’s test results.')
    table(['Strategy','Condition','Algorithm','C','Text weight','CV macro-F1','Fold SD','Columns'],[
        [NAMES_EXPERIMENT[n],(w:=selection['experiments'][n]['winner'])['config']['condition'],w['config']['algorithm'],w['config']['C'],w['config']['text_weight'],f"{w['mean']:.3f}",f"{w['std']:.3f}",selection['experiments'][n]['metadata']['input_columns']]for n in [A,B]])
    table(['Feature condition','Best A CV macro-F1','Best B CV macro-F1'],[[c,*[f"{max(x['mean']for x in selection['comparisons'][n]if x['config']['condition']==c):.3f}"for n in [A,B]]]for c in protocol['feature_conditions']])
    table(['Algorithm','Best A CV macro-F1','Best B CV macro-F1'],[[c,*[f"{max(x['mean']for x in selection['comparisons'][n]if x['config']['algorithm']==c):.3f}"for n in [A,B]]]for c in protocol['algorithms']])
    add('The validation rule selects **'+NAMES_EXPERIMENT[selection['preferred']]+'**. The mean difference is small relative to fold variability. A’s selected configuration and its predictions reproduce the previous A exactly. B’s selected regularization and text weight differ from the previous run, so changes between the old and expanded B reflect the complete selection procedures, not a fixed-configuration causal test of added images.')
    add('## 8. Results on identical reserved images')
    for key,title in [('team_test','Team internal test: all eight categories'),('public_legacy','Original public diagnostic: four categories'),('public_reviewed','New shopping/social public test: two categories'),('public_test','All public test images: six categories'),('combined_diagnostic','Combined team + public diagnostic: all eight categories')]:
        add('### '+title)
        table(['Model','Correct / n','Accuracy','Macro-F1 over supported target categories'],[[NAMES_EXPERIMENT[n],f"{scores[n][key]['correct']}/{scores[n][key]['n']}",f"{scores[n][key]['accuracy']:.1%}",f"{scores[n][key]['supported_macro_f1']:.3f}"]for n in [A,B]])
    add('Supported macro-F1 averages the classes present in that evaluation subset; it is not directly comparable across subsets with different supported classes. Predictions outside those classes still count as accuracy errors. The machine-readable results also retain fixed-eight-class macro-F1.',
        f"Public images account for {scores[A]['public_test']['n']}/{scores[A]['combined_diagnostic']['n']} = {scores[A]['public_test']['n']/scores[A]['combined_diagnostic']['n']:.1%} of the combined set. The mixture was specified before this run’s fitting. Its score describes that composition, not an arbitrary future camera roll.")
    baseline=scores['majority_baseline']
    add(f"The training-majority baseline scores {baseline['correct']}/{baseline['n']} = {baseline['accuracy']:.1%} accuracy and {baseline['macro_f1']:.3f} macro-F1 on the team test.")
    table(['Model','Team accuracy 95% interval','Team macro-F1 95% bootstrap interval'],[[NAMES_EXPERIMENT[n],f"{scores[n]['team_test']['intervals']['accuracy_wilson_95'][0]:.1%}–{scores[n]['team_test']['intervals']['accuracy_wilson_95'][1]:.1%}",f"{scores[n]['team_test']['intervals']['macro_f1_bootstrap_95'][0]:.3f}–{scores[n]['team_test']['intervals']['macro_f1_bootstrap_95'][1]:.3f}"]for n in [A,B]])
    add('Wilson accuracy intervals and 2,000 image-level bootstrap resamples for macro-F1 illustrate uncertainty. They do not model residual app/contributor clustering. There was no predeclared numerical non-inferiority margin, so “reasonably close” remains a prototype tradeoff rather than a formal statistical finding.')
    add('### Per-category team performance')
    table(['Category','n','A precision','A recall','A F1','B precision','B recall','B F1'],[[NAMES[k],int(scores[A]['team_test']['per_class'][k]['support']),*[f"{scores[n]['team_test']['per_class'][k][m]:.3f}"for n in [A,B]for m in ['precision','recall','f1-score']]]for k in CLASSES])
    add('### Per-category public performance')
    table(['Category','n','A F1','B F1'],[[NAMES[k],int(scores[A]['public_test']['per_class'][k]['support']),*[f"{scores[n]['public_test']['per_class'][k]['f1-score']:.3f}"for n in [A,B]]]for k in CLASSES if scores[A]['public_test']['per_class'][k]['support']])
    add('## 9. Previous B versus expanded B on the same images',
        'The previous fitted B was replayed on all 164 current evaluation images without refitting. This avoids comparing its old 144-image score directly with the new model’s 164-image score.')
    table(['Fixed evaluation membership','Previous B accuracy','Expanded B accuracy','Change, percentage points'],[[title,f"{old[key]['accuracy']:.1%}",f"{scores[B][key]['accuracy']:.1%}",f"{100*(scores[B][key]['accuracy']-old[key]['accuracy']):+.1f}"]for key,title in [('team_test','Team: 61'),('public_legacy','Original public: 83'),('public_reviewed','New reviewed public: 20'),('legacy_combined_diagnostic','Original mixture: 144'),('combined_diagnostic','Expanded mixture: 164')]])
    add('The additional coverage is useful on the twenty reviewed public examples, but performance declines on the original team/public mixture. A changed selected SVM configuration, altered vocabulary/weights, limited sample counts, and older UI styles may contribute. These are possible explanations; no intervention established their causal importance. The report preserves both improvements and regressions.')
    add('## 10. Errors and limitations')
    predictions=list(csv.DictReader((study/'predictions.csv').open()))
    errors=[r for r in predictions if r['experiment']==B and r['correct']=='False']
    lookup={r['id']:r for r in rows}
    table(['Evaluation','True category','Predicted category','Errors'],[[partition,NAMES[label],NAMES[pred],count]for (partition,label,pred),count in sorted(Counter((r['partition'],r['label'],r['prediction'])for r in errors).items())])
    reviewed_errors=[r for r in errors if lookup[r['id']].get('cohort')=='reviewed_expansion']
    table(['Reviewed example','True category','Prediction'],[[lookup[r['id']]['review_id'],NAMES[r['label']],NAMES[r['prediction']]]for r in reviewed_errors])
    add('- Category correctness is measured against supplied folders and batch-approved labels. Mixed-content definitions and independent label agreement remain open issues.',
        '- The team holdout has been inspected and scored in earlier development. It is not a fresh independent test. Several classes contain only three to five team test examples.',
        '- Known app grouping is enforced where metadata exists; all 61 team test images lack app-family tags. Complete unseen-app or unseen-contributor performance is unproven.',
        '- Added source app identities inferred from Enrico resource IDs can be imperfect. Duplicate heuristics also miss some related images.',
        '- Public UIs are older Android screens. Rendering, language, app chrome, merchant style, and repeated templates can become shortcuts. No causal shortcut-learning test was performed.',
        '- The new public test contains ten images per added class. Large-looking changes there can depend on a few examples. Candidate selection and test composition determine what it covers.',
        '- The configuration search can adapt to the reused team validation folds. A/B models may use different feature settings, so their comparison measures complete training procedures.',
        '- Retrieval usefulness and actual personal intent were not evaluated in a user study. Native Windows execution remains unverified.')
    add('## 11. Working application and published models',
        'The normal app flow remains: choose a local folder → decode screenshots → extract OCR/CLIP/numeric features → apply saved transforms → predict a category → browse previews/filter/export CSV. No training happens when a folder is classified. Qwen and other annotation services are absent from the runtime.')
    table(['Artifact','Role'],[['models/classifier.joblib','Expanded B; this branch’s app default'],['models/A_team_only/classifier.joblib','Previous A comparison (same predictions as new A)'],['models/previous_B/classifier.joblib','Previous B comparison'],['models/reviewed-public/A_team_only/classifier.joblib','New run A'],['models/reviewed-public/B_team_plus_public/classifier.joblib','New run expanded B; same bytes as app default']])
    add('The default implements the user’s broader-coverage preference after reviewing the measured tradeoff. A remains the team-validation winner. Both selected candidates and the previous B can be used directly with --model. The deployment record preserves this distinction and all observed regressions. All raw team screenshots, personal filenames, and OCR transcripts remain local. Public screenshot bytes also remain local; source inventories and archive extraction code are published. Fitted-model publication, including learned vocabulary, was previously approved by the user.')
    add('## 12. Implementation changes and verification',
        '- Small public-loader extension: accept approved, reviewer-attributed, hash-bound image-specific labels while retaining the original strict source mappings.',
        '- One preparation helper appends the reviewed data to an immutable base study, preserving original assignments and rejecting collisions.',
        '- Evaluation adds legacy/reviewed public breakdowns, validates frozen evaluation counts, and checks both public and team image hashes against training membership. Cohort breakdowns do not duplicate predictions in pooled metrics.',
        '- Features, classifier implementations, parameter grid, class weighting, and application UI are unchanged. The report generator now derives numbers from saved outputs and frames the work around the prototype.',
        f"- {verification['tests_passed']} regression tests passed. Both newly published artifacts reproduced all 164 evaluation predictions after reload. New A matched the previous A on all 164 images.",
        '- The real folder-inference entry point reproduced predictions for three public images and separately handled one corrupt image and one unsupported file.',
        '- Training/evaluation blocked Python network connections; Qwen calls were zero. No further fitting or split/configuration changes followed test inspection.',
        '- Main and the previous experiment branch are unchanged. The old report is retained as the previous run, rather than rewritten with new results.')
    add('## 13. Reproduction',
        'Inference works from the published weights after the existing Mac or Windows setup. Exact training reproduction also requires the local private team images and prepared base study. The repository cannot independently reproduce those private inputs from a fresh clone.',
        'Download the MASC and Enrico archives linked in THIRD_PARTY.md into data/raw. The reviewed inventory fixes each image’s archive member, approved category, app identity, byte hash, and train/test assignment.',
        '```bash\n# Extend the exact existing study; do not re-split its team images.\n.venv/bin/python -m research.extend_public --base-study data/team-first/study --raw data/raw --output data/reviewed-public/study\n.venv/bin/python -m classifier train data/reviewed-public/study\n.venv/bin/python -m classifier evaluate data/reviewed-public/study\n.venv/bin/python -m pytest -q\n\n# Use the expanded B explicitly; it is also this branch’s app default.\n.venv/bin/python -m classifier predict "/path/to/screenshots" --model models/reviewed-public/B_team_plus_public/classifier.joblib --output data/expanded-results.json\n```',
        'On Windows, replace .venv/bin/python with .venv\\Scripts\\python.exe. Prepared directories cannot be silently overwritten; choose a new output path for a new run.',
        'Parent manifest SHA-256: `'+manifest['parent_manifest_sha256']+'`.',
        'Expanded manifest SHA-256: `'+manifest['manifest_sha256']+'`.',
        'Feature contract: `'+VERSION+'`.',
        'The next useful test is a separately collected, independently labeled batch of current screenshots with app/contributor identifiers. Freeze the selected pipeline and category definitions before collecting and scoring it.')
    add('## Supporting files',
        '- [Frozen protocol](protocol.json) and [extension audit](extension-audit.json)',
        '- [All 132 configuration results](cross-validation.csv)',
        '- [Anonymized split assignments](split-assignments.csv)',
        '- [Anonymized predictions](predictions.csv) and [aggregate scores](results.json)',
        '- [Verification and previous-model replay](verification.json)',
        '- [Approved public inventory](../../research/reviewed_public.csv)',
        '- [Previous run](../team-first/REPORT.md)')
    (output/'REPORT.md').write_text('\n'.join(lines))
    for filename in ['protocol.json','results.json','verification.json','extension-audit.json']:
        save_json(output/filename,read(filename))
    save_json(output/'selection.json',dict(preferred=selection['preferred'],manifest_sha256=selection['manifest_sha256'],
        experiments={n:dict(winner=info['winner'],metadata=info['metadata'],artifact=f'models/reviewed-public/{n}/classifier.joblib')for n,info in selection['experiments'].items()}))
    save_json(output/'deployment.json',dict(app_default='expanded B',previous_B_preserved=True,
        reason='User-authorized broader-coverage preference; improvement on expanded mixture with documented regressions',
        candidate_models=verification['model_replays'],current_default=json.loads((ROOT/'models/DEPLOYMENT.json').read_text()),previous_default=json.loads((ROOT/'models/previous_B/DEPLOYMENT.json').read_text())))
    cv=[]
    for name,comparisons in selection['comparisons'].items():
        for item in comparisons:
            cv.append(dict(experiment=name,**item['config'],fold_1=item['fold_macro_f1'][0],fold_2=item['fold_macro_f1'][1],fold_3=item['fold_macro_f1'][2],mean=item['mean'],std=item['std'],mean_columns=item['mean_columns'],public_fold_1=item['public_rows_by_fold'][0],public_fold_2=item['public_rows_by_fold'][1],public_fold_3=item['public_rows_by_fold'][2]))
    write_csv(output/'cross-validation.csv',cv)
    write_csv(output/'split-assignments.csv',[dict(image=aliases[r['id']],source=r['source'],label=r['label'],label_origin=r['label_origin'],partition=r['partition'],fold=r.get('fold',''),group=groups[r['group']],previously_seen=r['previously_seen'],cohort=r.get('cohort','original'))for r in rows])
    write_csv(output/'predictions.csv',[dict(r,id=aliases[r['id']])for r in predictions])
    print(output/'REPORT.md')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',required=True)
    parser.add_argument('--output',default='reports/reviewed-public')
    args=parser.parse_args()
    build(args.study,args.output)
