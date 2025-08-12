class BPETokenizer {
  constructor() {
    this.vocab = new Map(); // Stores token string -> token ID
    this.idToToken = new Map(); // Stores token ID -> token string
    this.merges = []; // Stores learned merge rules as [token1_id, token2_id]
    this.nextId = 0; // Counter for assigning new token IDs

    // Initialize vocabulary with single-byte characters (0-255)
    for (let i = 0; i < 256; i++) {
      const byteChar = String.fromCharCode(i);
      this.vocab.set(byteChar, this.nextId);
      this.idToToken.set(this.nextId, byteChar);
      this.nextId++;
    }
  }

  textToBytes(text) {
    return new TextEncoder().encode(text);
  }

  bytesToText(bytes) {
    return new TextDecoder().decode(new Uint8Array(bytes));
  }

  getTokenId(tokenStr) {
    if (!this.vocab.has(tokenStr)) {
      this.vocab.set(tokenStr, this.nextId);
      this.idToToken.set(this.nextId, tokenStr);
      this.nextId++;
    }
    return this.vocab.get(tokenStr);
  }

  getTokenString(id) {
    return this.idToToken.get(id);
  }

  encode(text) {
    const bytes = this.textToBytes(text);
    let tokens = Array.from(bytes).map((byte) =>
      this.getTokenId(String.fromCharCode(byte))
    );

    for (const [token1Id, token2Id] of this.merges) {
      const newTokens = [];
      let i = 0;

      while (i < tokens.length) {
        if (
          i + 1 < tokens.length &&
          tokens[i] === token1Id &&
          tokens[i + 1] === token2Id
        ) {
          const mergedTokenStr =
            this.getTokenString(token1Id) + this.getTokenString(token2Id);
          const mergedTokenId = this.getTokenId(mergedTokenStr);
          newTokens.push(mergedTokenId);
          i += 2;
        } else {
          newTokens.push(tokens[i]);
          i += 1;
        }
      }
      tokens = newTokens;
    }

    return tokens;
  }

  decode(tokenIds) {
    const tokenStrings = tokenIds.map((id) => this.getTokenString(id));
    const text = tokenStrings.join("");
    return text;
  }

  async train(corpus, num_merges) {
    let processedCorpus = typeof corpus === "string" ? [corpus] : corpus;
    let wordList = processedCorpus.map((word) =>
      Array.from(this.textToBytes(word))
    );

    for (let i = 0; i < num_merges; i++) {
      const pairCounts = this.getPairFrequencies(wordList);

      if (pairCounts.size === 0) {
        console.log("No more unique pairs to merge. Stopping training.");
        break;
      }

      let mostFrequentPairStr = null;
      let maxFreq = -1;
      for (const [pairStr, freq] of pairCounts.entries()) {
        if (freq > maxFreq) {
          maxFreq = freq;
          mostFrequentPairStr = pairStr;
        }
      }

      if (!mostFrequentPairStr) break;

      const [token1Id, token2Id] = mostFrequentPairStr.split(",").map(Number);

      const mergedTokenStr =
        this.getTokenString(token1Id) + this.getTokenString(token2Id);
      const mergedTokenId = this.getTokenId(mergedTokenStr);

      this.merges.push([token1Id, token2Id]);

      const newWordList = [];
      for (const word of wordList) {
        const newWord = [];
        let k = 0;
        while (k < word.length) {
          if (
            k + 1 < word.length &&
            word[k] === token1Id &&
            word[k + 1] === token2Id
          ) {
            newWord.push(mergedTokenId);
            k += 2;
          } else {
            newWord.push(word[k]);
            k += 1;
          }
        }
        newWordList.push(newWord);
      }
      wordList = newWordList;
    }
  }

  getPairFrequencies(wordList) {
    const pairCounts = new Map();
    for (const word of wordList) {
      for (let i = 0; i < word.length - 1; i++) {
        const pair = `${word[i]},${word[i + 1]}`;
        pairCounts.set(pair, (pairCounts.get(pair) || 0) + 1);
      }
    }
    return pairCounts;
  }
}
