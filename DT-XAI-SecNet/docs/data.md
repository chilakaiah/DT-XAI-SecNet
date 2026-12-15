# Preparing benchmark files

Acquire the releases from their providers under their respective terms. Preserve raw files outside version control. No network downloads, credentials or automatic access requests occur in the code.

| Directory under data/raw | Source named by the paper | Expected inputs |
|---|---|---|
| swat | [SWaT 2015](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/swat/) | Separate normal and attack files, Timestamp and Normal/Attack |
| wadi | [WADI A1](https://www.sutd.edu.sg/itrust/itrust-labs/datasets/dataset-characteristics/wadi/) | Separate files, Date and Time, signed labels or event intervals |
| hai | [HAI 20.07](https://github.com/icsdataset/hai) | Timestamped CSVs with attack indicator, combined chronologically |
| edge | [Edge-IIoTset](https://www.kaggle.com/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot) | Ordered records with frame.time or epoch, Attack_label and Attack_type |

The most portable input is CSV with columns `time,binary,class` and numeric feature columns. Use one-second timestamps on process datasets. Edge uses ordered records. Pre-shuffled files with no recoverable timestamps cannot reproduce the study. Every row must have a known binary label or a declared source of labels. For multi-class data the class must be a zero-based ID in configs/settings.yaml order or an equivalent name. Inspect names, numbering, units, time zones, date order and header offsets for your release. Preserve file boundaries between SWaT or WADI streams. HAI and Edge combine files in time order. Exclude duplicates across alternative releases and exclude derived labels, identifiers, time proxies and post-event fields from features.

## Per-dataset schema

Create schema.yaml inside the corresponding dataset folder. This example shows syntax only. Replace every example column, pairing and bound with verified metadata. Use a positive criticality of 3, 2 or 1 as documented. Undeclared columns default to 1. Only include columns that vary during training.

```yaml
files:
  - path: normal.xlsx
    header: 1
    normal: true
  - path: observations.csv
    header: 0
    sep: ","
    decimal: "."
    binary: Normal/Attack
    events: events.csv
timestamp: Timestamp
dayfirst: true
features: [measurement_A, measurement_B, command_C]
controls: [command_C]
links: [[measurement_A, command_C]]
groups: [[measurement_A, measurement_B], [command_C]]
criticality: {measurement_A: 3, measurement_B: 2}
max_missing: 0.5
rules:
  - terms: {measurement_A: 1, measurement_B: -1}
    min: -0.2
    max: 0.2
```

The optional events CSV has exactly three columns in this order with a header. Use ISO start and end times inclusive, in the same timezone as the data. The final column is a class ID or name. Resolve overlapping attacks into a single combined annotation first. The program respects supplied binary positives and fills interval labels from this file. With intervals alone, uncovered timestamps are treated as normal. No inferred attack types are substituted. For binary-only runs omit events if a binary column exists.

- Inputs support CSV and XLSX. Header rows are zero-based. For WADI set `date: Date`, `timestamp: Time`, `signed: true` for +1 normal and −1 attack. For epoch time set `unit: s` or `unit: ms`. A pandas timestamp `format` can also be supplied. Set `category` for a custom class column. Add `aliases: {custom_name: 2}` for documented class synonyms.
- Use `features` to whitelist actual inputs. Alternatively specify `drop` for extra fields. Use `categorical` for low-cardinality protocol/device fields. One-hot levels retained by training determine feature names, e.g. protocol_MQTT. List retained rate, count and indicator columns under `network`. Precompute per-device protocol indicators and order/state flags when the release exposes them. Avoid directly encoding identifiers that reveal attack labels.
- For `--task shared` provide a `shared` mapping vector in HAI and WADI schemas, indexed by local class ID. Outputs are 0 normal, 1 sensor, 2 actuator, 3 combined. Ambiguous local categories must be adjudicated using event annotations before mapping.
- Groups partition the retained columns once. Separate control groups allow current commands to predict sensor groups without using the current value of a response to predict itself. Control values should be discrete for the transition check. Linear constraints use scaled units. The supplementary state counts (51, 93, 59, 46) and pair counts (26, 34, 22, 0) are reference metadata. Compare them with the actual retained columns and links in config.json.
- Without a schema the adapter attempts common names and reads all CSV/XLSX files except events.csv. Its process twin uses a generic autoregression if control mappings are absent. Missing context factors are removed and weights renormalized. This fallback cannot validate plant-specific topology.
- Every training class must be present. The twin requires clean training and validation windows. The loader raises an error if these conditions fail. Review manifests or annotations in that case. Never use test labels to force class balance. For ordered data with timestamp gaps, windows spanning a non-unit process interval are discarded.
