// Deliver 10 ms packets without blocking the browser audio thread.
class Mic extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(sampleRate / 100);
    this.offset = 0;
    this.sequence = 0;
  }
  process(inputs) {
    const channel = inputs[0]?.[0];
    if (!channel) return true;
    for (const sample of channel) {
      this.buffer[this.offset++] = sample;
      if (this.offset === this.buffer.length) {
        const packet = new ArrayBuffer(4 + this.buffer.byteLength);
        new DataView(packet).setUint32(0, this.sequence++, true);
        new Float32Array(packet, 4).set(this.buffer);
        this.port.postMessage(packet, [packet]);
        this.offset = 0;
      }
    }
    return true;
  }
}
registerProcessor('voice-mic', Mic);
