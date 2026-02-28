import { useState } from 'react';
import CameraCapture from './components/CameraCapture';
import ImageUploader from './components/ImageUploader';
import { UploadResponse } from './types';

function App() {
    const [encodingId, setEncodingId] = useState<string | null>(null);
    const [uploadDone, setUploadDone] = useState<boolean>(false);

    const handleCapture = (id: string) => {
        setEncodingId(id);
    };

    const handleUpload = (result: UploadResponse) => {
        console.log('Upload result:', result);
        setUploadDone(true);
    };

    return (
        <div style={{ maxWidth: '800px', margin: '0 auto', padding: '20px' }}>
            <h1 style={{ textAlign: 'center', color: '#1a1a2e' }}>🔐 FaceVaultAI</h1>
            <p style={{ textAlign: 'center', color: '#666', marginBottom: '30px' }}>
                AI-Powered Face Recognition Image Filter
            </p>

            {/* Step 1: Face Capture */}
            {!encodingId && (
                <CameraCapture onCapture={handleCapture} />
            )}

            {/* Step 2: Image Upload */}
            {encodingId && !uploadDone && (
                <div>
                    <div style={{
                        textAlign: 'center',
                        padding: '10px',
                        backgroundColor: '#dcfce7',
                        borderRadius: '8px',
                        marginBottom: '20px',
                    }}>
                        ✅ Face captured! Encoding: {encodingId.substring(0, 20)}...
                        <button
                            onClick={() => { setEncodingId(null); setUploadDone(false); }}
                            style={{
                                marginLeft: '12px',
                                padding: '4px 12px',
                                fontSize: '12px',
                                cursor: 'pointer',
                                border: '1px solid #16a34a',
                                borderRadius: '4px',
                                backgroundColor: 'white',
                                color: '#16a34a',
                            }}
                        >
                            🔄 Recapture
                        </button>
                    </div>
                    <ImageUploader onUpload={handleUpload} />
                </div>
            )}

            {/* Step 3: Ready for processing */}
            {uploadDone && (
                <div style={{ textAlign: 'center', padding: '40px' }}>
                    <h2>🎉 Ready to Process!</h2>
                    <p>Face captured and images uploaded.</p>
                    <p>Encoding: {encodingId}</p>
                    <p style={{ color: '#666', marginTop: '20px' }}>
                        (Next step: Start Matching button — coming soon!)
                    </p>
                    <button
                        onClick={() => { setEncodingId(null); setUploadDone(false); }}
                        style={{
                            marginTop: '20px',
                            padding: '10px 24px',
                            fontSize: '16px',
                            cursor: 'pointer',
                            backgroundColor: '#3b82f6',
                            color: 'white',
                            border: 'none',
                            borderRadius: '8px',
                        }}
                    >
                        🔄 Start Over
                    </button>
                </div>
            )}
        </div>
    );
}

export default App;