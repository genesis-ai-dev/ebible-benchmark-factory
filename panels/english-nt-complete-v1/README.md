# English-source NT-complete language panel

Frozen, outcome-blind sample of 18 target languages for English-source
eBible experiments. Source is `eng-engULB.txt`. No model scores were
inspected while choosing the list.

Use this panel when the claim is about low-resource translation *and* you
need a few high-resource anchors. Language is the top-level sampling unit.
Verse selection still happens later in `prepare_data.py`.

## Gates

1. **Completeness.** Best eBible edition per ISO 639-3. Protestant NT at
   least 90% valid and all 27 NT books present. OT is recorded, not required.
2. **Low-resource.** Absent from FLORES-200 and no dedicated Wikipedia
   edition. eBible verse count is not a resource measure.
3. **High-resource anchors.** German, Spanish, and Hindi. Hindi was chosen
   over Urdu because `hin-hin2017.txt` is NT-complete and adds Devanagari
   beside two Latin anchors. Urdu remains the documented alternate.
4. **Diversity.** One sparse language per genealogical Glottolog family.
   Bookkeeping and other non-genealogical trees are excluded. Cover all six
   macroareas first, then new scripts, then fill from the least-represented
   macroarea.

694 ISO codes passed the NT gate. 613 were sparse and genealogical. 15
sparse families plus 3 anchors were selected.

## Selected languages

| Role | ISO | Language | Family | Area | Script | NT | Edition |
|---|---|---|---|---|---|---:|---|
| high | deu | German | Indo-European | Eurasia | Latin | 100% | `deu-deuelo.txt` |
| high | spa | Spanish | Indo-European | Eurasia | Latin | 100% | `spa-spabes.txt` |
| high | hin | Hindi | Indo-European | Eurasia | Devanagari | 100% | `hin-hin2017.txt` |
| sparse | vid | Vidunda | Atlantic-Congo | Africa | Latin | 100% | `vid-vid.txt` |
| sparse | dif | Dieri | Pama-Nyungan | Australia | Latin | 100% | `dif-dif.txt` |
| sparse | hlt | Nga La | Sino-Tibetan | Eurasia | Latin | 100% | `hlt-hltmcsb.txt` |
| sparse | vmy | Ayautla Mazatec | Otomanguean | North America | Latin | 100% | `vmy-vmyNT.txt` |
| sparse | kue | Kuman | Nuclear Trans New Guinea | Papunesia | Latin | 100% | `kue-kue.txt` |
| sparse | gun | Mbyá Guaraní | Tupian | South America | Latin | 100% | `gun-gun.txt` |
| sparse | aii | Assyrian Neo-Aramaic | Afro-Asiatic | Eurasia | Syriac | 100% | `aii-aii.txt` |
| sparse | nlx | Nahali-Baglani | Indo-European | Eurasia | Devanagari | 100% | `nlx-nlx.txt` |
| sparse | juy | Juray | Austroasiatic | Eurasia | Odia | 100% | `juy-juy.txt` |
| sparse | sus | Susu | Mande | Africa | Arabic | 99.8% | `sus-susa.txt` |
| sparse | cuk | San Blas Kuna | Chibchan | South America | Latin | 100% | `cuk-cuk.txt` |
| sparse | ttc | Tektiteko | Mayan | North America | Latin | 100% | `ttc-ttcNT.txt` |
| sparse | att | Pamplona Atta | Austronesian | Papunesia | Latin | 100% | `att-att.txt` |
| sparse | bvr | Burarra | Maningrida | Australia | Latin | 99.4% | `bvr-bvr.txt` |
| sparse | ter | Terena-Kinikinao-Chane | Arawakan | South America | Latin | 100% | `ter-terNT.txt` |

Assyrian Neo-Aramaic is the only language reused from the earlier
eight-language screen. It won the Afro-Asiatic slot on script diversity,
not by reservation. Martu Wangka is absent because it covers only 66% of
the NT.

## Reproduce

```bash
ebiblebench select-panel \
  --corpus-dir "$EBIBLE_CORPUS_DIR" \
  --output panels/english-nt-complete-v2
```

The existing directory is immutable. A new selection writes a new directory.
Hashes of Glottolog, FLORES-200 codes, the Wikimedia site matrix, ISO 639-3,
and the English source are in `provenance.json`.
