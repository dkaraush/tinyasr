// Optional local speaker models installed by tinyasr/setup-speakers.sh.
const {existsSync} = require('node:fs');
const {join} = require('node:path');
const {homedir} = require('node:os');

module.exports = function speakerModel(count){
  const dir = join(homedir(), '.cache/tinyasr');
  const addon = join(dir, 'node_modules/sherpa-onnx-node');
  const segmentation = join(dir, 'segmentation.onnx');
  const embedding = join(dir, 'embedding.onnx');
  if (![addon, segmentation, embedding].every(file=>existsSync(file)))
    return;
  const {OfflineSpeakerDiarization} = require(addon);
  const model = new OfflineSpeakerDiarization({
    segmentation: {pyannote: {model:segmentation, windowShiftRatio:0.1}},
    embedding: {model:embedding},
    clustering: {numClusters:count, threshold:0.5},
    minDurationOn:0.2, minDurationOff:0.5,
  });
  // The JS wrapper only exposes process(). The native addon also reports
  // completed and total speaker embeddings during asynchronous processing.
  const {offlineSpeakerDiarizationProcessAsync} = require(join(addon, 'addon.js'));
  return (samples, onProgress)=>{
    if (!offlineSpeakerDiarizationProcessAsync){
      onProgress();
      return model.process(samples);
    }
    return offlineSpeakerDiarizationProcessAsync(model.handle, samples, onProgress);
  };
};
