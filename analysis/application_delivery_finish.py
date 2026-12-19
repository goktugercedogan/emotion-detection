"""Add application instructions after the measured export and audits pass."""
import argparse
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from ser.util import digest, read, stamp, write


MAC_LAUNCHER = r'''#!/bin/bash
set -e
cd "$(dirname "$0")"
PYTHON_BIN=""
for candidate in python3.12 python3.11 python3.13 python3; do
  if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys; assert (3,11) <= sys.version_info[:2] <= (3,13)' 2>/dev/null; then
    PYTHON_BIN="$candidate"
    break
  fi
done
if [ -z "$PYTHON_BIN" ]; then
  echo "Python 3.11, 3.12 veya 3.13 gerekiyor. python.org üzerinden kurup tekrar aç."
  read -r -p "Kapatmak için Enter... "
  exit 1
fi
if [ ! -x .venv/bin/python ]; then "$PYTHON_BIN" -m venv .venv; fi
if [ ! -f .venv/ser_dependencies_ready ]; then
  echo "İlk kurulum: bağımlılıklar indiriliyor. İnternet bağlantısı gerekiyor."
  .venv/bin/python -m pip install -r requirements-inference.txt
  touch .venv/ser_dependencies_ready
fi
echo "Uygulama hazırlanıyor. Aşağıda sunucu başlayınca http://127.0.0.1:8765 adresini aç."
echo "Kapatmak için bu pencerede Ctrl+C. Ses dosyaları kaydedilmez."
.venv/bin/python launch.py
'''


def finish(root):
    root = Path(root)
    scope = read(root / 'status/application_scope.json')
    assert scope['user_approved'] and not scope['final_test_consulted_at_scope_change']
    assert read(root / 'status/application_training_complete.json')['state'] == 'completed'
    assert read(root / 'status/portable_export_verification.json')['state'] == 'passed'
    assert (root / 'reports/quality_gate/selected_model_ood.json').exists()
    post = read(root / 'status/postprocessing_state.json')
    assert post.get('gui_combined_metrics') == 'completed', 'Complete final report QA first'
    winner = read(root / 'status/selection_lock.json')['winner']
    bundle = root / 'portable' / winner
    metrics = read(root / 'runs' / winner / 'metrics.json')
    report = root / 'reports/RESULTS_REPORT.md'
    heading = '## User-approved application delivery scope'
    if heading not in report.read_text():
        report.write_text(report.read_text() + '\n\n' + heading + '\n\n'
            'Full seed123 was completed. Full seed2026 and Partial seeds123/2026 '
            'were omitted by user instruction before final testing. '
            'Seed statistics describe completed runs only.\n')
    shutil.copyfile(report, bundle / 'reports/RESULTS_REPORT.md')
    text = f'''# Ses duygu modeli — kullanım

Model: `{winner}`.

## Mac'te başlat

1. Bu ZIP'i aç; model klasörünü tamamen çıkar.
2. Python 3.11–3.13 kurulu olmalı (3.12 önerilir).
3. `BASLAT_MAC.command` dosyasını aç. İlk kurulum internetten Python bağımlılıklarını indirir.
4. Sunucu başladıktan sonra tarayıcıda **http://127.0.0.1:8765** adresini aç.
5. WAV/FLAC/OGG dosyanı seç, **Analiz et** düğmesine bas.

Dosya doğrudan açılmıyorsa bu klasörde Terminal açıp `bash BASLAT_MAC.command` çalıştır.
Mikrofonla kayıt, tarayıcı mikrofon izni ve WebM çözmek için yerel ffmpeg kurulumu gerektirebilir.
WAV dosyası yükleme, mikrofon izni gerektirmez. Terminalde Ctrl+C sunucuyu kapatır.
Bağımlılıklar bir kez kurulduktan sonra model ve VAD dosyaları pakettedir; internet gerekmez.

## Sunumda deneme

3–8 saniyelik, tek kişinin konuştuğu temiz **İngilizce** kayıt kullan.
Sınıflar: neutral=nötr, happy=mutlu, sad=üzgün, angry=öfkeli,
fearful=korkulu, disgust=tiksinmiş. `Uncertain`, modelin güven eşiğini geçmediğini belirtir.
Sesin tonu önemlidir; yalnızca cümlenin kelime anlamına göre karar vermez.
Sesler sunucuda saklanmaz. Sonuçlar bağlantısı ölçülen raporları açar.

## Ölçülen sonuç

Konuşmacıları eğitimden ayrılmış814 İngilizce test kaydı:
doğruluk **{metrics['accuracy']:.2%}**, UAR **{metrics['uar']:.2%}**,
macro F1 **{metrics['macro_f1']:.2%}**. Bu ölçümler reddedilen örnekleri de içerir.
Seçim doğrulama kümesine göre, sıcaklık ve güven eşiği ayrı kalibrasyon kümesine göre belirlendi.
Bu veri kümeleri oyunculukla ifade edilen duygular içerir; kişisel/doğal kayıtlarında aynı doğruluk garanti edilmez.
Eğitim tekrarı sayısı kullanıcı isteğiyle azaltıldı; kalan üç ince ayar eğitimi başlatılmadı.

## Doğrulama sınırı

Paket, Colab CPU FP32 üzerinde gerçek seslerle ve ağ bağlantıları engellenerek sınandı.
Mac'te ilk açılış, tarayıcı mikrofon izni ve Mac gecikme süresi ayrıca kontrol edilmelidir.
'''
    (bundle / 'KULLANIM_TR.md').write_text(text)
    launcher = bundle / 'BASLAT_MAC.command'
    launcher.write_text(MAC_LAUNCHER)
    launcher.chmod(0o755)
    subprocess.run(['bash', '-n', str(launcher)], check=True)
    write(bundle / 'status/application_scope.json', scope)
    manifest = read(bundle / 'package_manifest.json')
    manifest['application_delivery_at'] = stamp()
    manifest['files'] = {str(p.relative_to(bundle)): digest(p)
        for p in bundle.rglob('*') if p.is_file()
        and p.name != 'package_manifest.json' and '__pycache__' not in p.parts}
    write(bundle / 'package_manifest.json', manifest)
    # Preserve every earlier verified archive. Publish only a fully checked new ZIP.
    with tempfile.NamedTemporaryFile(dir=root / 'portable', suffix='.application.zip', delete=False) as f:
        temporary = Path(f.name)
    with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_STORED, allowZip64=True) as z:
        for p in sorted(bundle.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                z.write(p, str(p.relative_to(bundle.parent)))
    with zipfile.ZipFile(temporary) as z:
        assert z.testzip() is None
        assert z.read(winner + '/KULLANIM_TR.md').decode() == text
        assert z.read(winner + '/status/application_scope.json') == (bundle / 'status/application_scope.json').read_bytes()
    sha = digest(temporary)
    destination = root / 'portable' / (winner + '_application_' + sha[:16] + '.zip')
    temporary.replace(destination)
    assert digest(destination) == sha
    post.update(portable_zip=str(destination), portable_sha256=sha,
        application_instructions='included', local_mac_gui='pending', application_finished=stamp())
    write(root / 'status/postprocessing_state.json', post)
    (root / 'status/ARTIFACT_INDEX.md').write_text(
        '# English SER application delivery\n\nSelected: ' + winner
        + '\n\nPortable ZIP: ' + str(destination) + '\n\nSHA256: ' + sha
        + '\n\nReports: ' + str(report) + '\n\nOffline CPU verification: passed.'
        + '\n\nMac launch: extract the ZIP, read KULLANIM_TR.md, open BASLAT_MAC.command.'
        + '\n\nLocal Mac GUI and browser microphone permission checks remain pending.\n')
    completion = read(root / 'reports/completion_manifest.json')
    completion['files'] = {str(p.relative_to(root / 'reports')): digest(p)
        for p in (root / 'reports').rglob('*') if p.is_file() and p.name != 'completion_manifest.json'}
    write(root / 'reports/completion_manifest.json', completion)
    write(root / 'status/application_delivery.json', {'state': 'offline_verified_mac_launch_pending',
        'selected_run': winner, 'portable_zip': str(destination), 'sha256': sha,
        'accuracy': metrics['accuracy'], 'uar': metrics['uar'], 'macro_f1': metrics['macro_f1'],
        'omitted_runs': scope['omitted_runs'], 'at': stamp()})
    print('APPLICATION_DELIVERY_SAVED', destination, sha, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/content/drive/MyDrive/GPT_SER_PROJECT')
    finish(parser.parse_args().root)
