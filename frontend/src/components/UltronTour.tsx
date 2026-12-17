import { useEffect, useRef, useState } from 'react';
import { Check, Mic, Square } from 'lucide-react';
import { authHeaders } from '../lib/api';

/** First-run tour of the Ultron window; step VOICE records the owner's voiceprint. */
export const VOICE = 4;
const MAX_MS = 10000;

type Clip = { blob: Blob; secs: number };
type Voice = { lines: string[]; enrolled: boolean } | null;

// What Ultron can do, grouped, with something to say for each (matches its tools).
const SKILLS: Array<[string, string, string]> = [
  ['일상', '날씨, 웹 검색, 뉴스, 알림, 구글 캘린더, 아침 브리핑', '“프라이데이, 6시에 엄마한테 전화하라고 알려 줘”'],
  ['메일', '안 읽은 지메일을 읽고 답장 초안을 써요. “네”라고 하기 전엔 보내지 않아요', '“프라이데이, 새 메일 있어?”'],
  ['내 PC', '프로그램과 사이트 열고 닫기, 파일 찾기와 옮기기, 음악과 볼륨, 밝기, 잠금, 절전, 시작 프로그램, 임시 파일 정리', '“프라이데이, 스포티파이 열고 볼륨 올려 줘”'],
  ['화면과 브라우저', '화면에 뭐가 있는지 읽고, 브라우저를 조작해요 (열기, 클릭, 입력, 읽기)', '“프라이데이, 화면에 뭐 있어?”'],
  ['기억', '알려 준 것을 기억하고, 떠올리거나 잊어요', '“프라이데이, 나 서울 산다고 기억해 줘”'],
  ['보안', '허가받은 프로그램에 대한 버그 바운티 정찰, 발견 내용과 보고서', '“프라이데이, example.com 버그 바운티 시작해”'],
  ['내 목소리', '목소리를 배우면 주인님 목소리에만 답해요. 설정에서 언제든 초기화할 수 있어요', '“프라이데이, 내 목소리 학습해 줘” · “내 목소리 지워 줘”'],
];

export function UltronTour({ start, onClose }: { start: number; onClose: () => void }) {
  const [step, setStep] = useState(start);
  const [voice, setVoice] = useState<Voice>(null);
  useEffect(() => {
    fetch('/v1/ultron/voice', { headers: authHeaders() })
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => d && setVoice(d))
      .catch(() => undefined);
  }, []);
  const steps = ['환영', '말 걸기', '할 수 있는 일', '화면 구성', '내 목소리', '준비 완료'];
  const last = step === steps.length - 1;
  // Skipping or finishing without a voiceprint still asks for one (it's what keeps
  // Ultron from obeying its own voice, videos and other people). "Later" on that step closes.
  const close = () => (voice && !voice.enrolled && step !== VOICE ? setStep(VOICE) : onClose());
  return (
    <div className="jv-scrim jv-tour-scrim">
      <section className="jv-panel jv-tour" role="dialog" aria-modal="true" aria-label={`처음 안내: ${steps[step]}`}>
        <div className="jv-tour-dots" aria-hidden>
          {steps.map((s, i) => <span key={s} className={i === step ? 'on' : i < step ? 'done' : ''} />)}
        </div>
        <small className="jv-tour-count">{step + 1} / {steps.length} 단계 · {steps[step]}</small>
        {step === 0 && (
          <>
            <h2>저는 프라이데이입니다</h2>
            <p>이 PC의 비서예요. 질문에 답하고, PC를 조작하고, 메일을 읽고, 알림을 맞추고, 시스템을 살펴요. 모두 말로 할 수 있어요.</p>
            <p>이 짧은 안내에서 화면을 둘러보고 주인님 목소리를 배워요. 그래야 주인님 말만 따를 수 있어요. 1분쯤 걸려요.</p>
          </>
        )}
        {step === 1 && (
          <>
            <h2>말 걸기</h2>
            <ul>
              <li><b>“프라이데이”</b>라고 부른 뒤 말하세요. 제가 답한 뒤 잠시 동안은 그냥 이어서 말해도 돼요.</li>
              <li><kbd>스페이스바</kbd>나 구슬을 누르면 듣기를 켜고 끌 수 있어요.</li>
              <li>제가 말할 때 끼어들거나 <b>“그만”</b>이라고 하면 멈춰요.</li>
              <li>글로 쓰고 싶으면 아래 입력창을 쓰세요.</li>
              <li>보내기, 지우기, 결제, 게시는 주인님이 <b>“네”</b>라고 해야 해요.</li>
            </ul>
          </>
        )}
        {step === 2 && (
          <>
            <h2>할 수 있는 일</h2>
            <dl className="jv-skills">
              {SKILLS.map(([name, what, ex]) => (
                <div key={name}>
                  <dt>{name}</dt>
                  <dd>{what}<small>{ex}</small></dd>
                </div>
              ))}
            </dl>
          </>
        )}
        {step === 3 && (
          <>
            <h2>화면 구성</h2>
            <ul>
              <li><b>왼쪽:</b> 우리가 나눈 대화 기록.</li>
              <li><b>오른쪽:</b> 시스템 상태(CPU, 메모리, 그래픽, 두뇌 속도), 지금 하는 일, 자체 점검.</li>
              <li>카드 제목을 누르면 접을 수 있어요.</li>
              <li><b>오른쪽 위:</b> 제가 한 일과 설정. 설정에서 목소리를 초기화하거나 이 안내를 다시 볼 수 있어요.</li>
            </ul>
          </>
        )}
        {step === VOICE && <VoiceSetup voice={voice} setVoice={setVoice} />}
        {last && (
          <>
            <h2>준비됐어요</h2>
            <p>이렇게 말해 보세요:</p>
            <ul>
              <li>“프라이데이, 서울 날씨 어때?”</li>
              <li>“프라이데이, 화면에 뭐 있어?”</li>
              <li>“프라이데이, 십 분 뒤에 스트레칭하라고 알려 줘.”</li>
            </ul>
            <p><kbd>스페이스바</kbd>를 누르면 듣기 시작해요.</p>
          </>
        )}
        <footer className="jv-tour-foot">
          {!last && <button className="jv-reset" onClick={step === VOICE ? onClose : close}>{step === VOICE ? '나중에' : '안내 건너뛰기'}</button>}
          <span />
          {step > 0 && <button className="jv-reset" onClick={() => setStep(step - 1)}>이전</button>}
          <button className="jv-reset jv-go" onClick={() => (last ? close() : setStep(step + 1))} autoFocus>
            {last ? '끝내기' : '다음'}
          </button>
        </footer>
      </section>
    </div>
  );
}

function VoiceSetup({ voice, setVoice }: { voice: Voice; setVoice: (v: Voice) => void }) {
  const lines = voice?.lines ?? [];
  const enrolled = !!voice?.enrolled;
  const setEnrolled = (e: boolean) => setVoice({ lines, enrolled: e });
  const [clips, setClips] = useState<(Clip | null)[]>([null, null, null]);
  const [rec, setRec] = useState<number | null>(null); // line being recorded
  const [secs, setSecs] = useState(0);
  const [status, setStatus] = useState('');
  const recRef = useRef<{ r: MediaRecorder; stream: MediaStream; t0: number; timer: number } | null>(null);

  useEffect(() => () => recRef.current?.stream.getTracks().forEach((t) => t.stop()), []);

  const stop = () => recRef.current?.r.state === 'recording' && recRef.current.r.stop();

  const record = async (i: number) => {
    if (rec !== null) return stop();
    setStatus('');
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } });
      const r = new MediaRecorder(stream);
      const parts: Blob[] = [];
      r.ondataavailable = (e) => e.data.size && parts.push(e.data);
      const t0 = performance.now();
      r.onstop = () => {
        clearInterval(recRef.current?.timer);
        stream.getTracks().forEach((t) => t.stop());
        const s = (performance.now() - t0) / 1000;
        recRef.current = null;
        setRec(null);
        if (s < 1.5) return setStatus('너무 짧아요. 녹음을 누르고 문장을 끝까지 읽은 뒤 멈춰 주세요.');
        setClips((c) => c.map((x, j) => (j === i ? { blob: new Blob(parts, { type: r.mimeType }), secs: s } : x)));
      };
      r.start();
      const timer = window.setInterval(() => {
        const ms = performance.now() - t0;
        setSecs(ms / 1000);
        if (ms > MAX_MS) r.stop();
      }, 100);
      recRef.current = { r, stream, t0, timer };
      setSecs(0);
      setRec(i);
    } catch (e) {
      setStatus(`마이크를 쓸 수 없어요: ${(e as Error).message}`);
    }
  };

  const save = async () => {
    const form = new FormData();
    clips.forEach((c, i) => c && form.append(`clip${i}`, c.blob, `clip${i}.webm`));
    setStatus('목소리를 배우는 중…');
    try {
      const r = await fetch('/v1/ultron/voice', { method: 'POST', headers: authHeaders(), body: form });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(d.detail || `error ${r.status}`);
      setEnrolled(true);
      setClips([null, null, null]);
      setStatus('완료! 이제부터 주인님 목소리에만 답할게요.');
    } catch (e) {
      setStatus(`저장하지 못했어요: ${(e as Error).message}`);
    }
  };

  const forget = async () => {
    await fetch('/v1/ultron/voice', { method: 'DELETE', headers: authHeaders() }).catch(() => undefined);
    setEnrolled(false);
    setStatus('지웠어요. 다시 녹음하기 전까지는 누구 목소리든 답해요.');
  };

  const next = clips.findIndex((c) => !c);
  return (
    <>
      <h2>내 목소리</h2>
      <p>
        {enrolled
          ? '이미 주인님 목소리를 알고 있어요. 다시 녹음하면 바꿀 수 있어요.'
          : '평소 목소리로 문장을 하나씩 소리 내어 읽어 주세요. 제 목소리, 영상 소리, 다른 사람과 주인님을 구별하는 데 써요.'}
      </p>
      <ol className="jv-voice">
        {(lines.length ? lines : ['…', '…', '…']).map((line, i) => (
          <li key={i} className={rec === i ? 'rec' : clips[i] ? 'ok' : i === next ? 'next' : ''}>
            <span className="jv-voice-line">“{line}”</span>
            <button
              className="jv-icon"
              onClick={() => void record(i)}
              disabled={!lines.length || (rec !== null && rec !== i)}
              aria-label={rec === i ? '녹음 멈춤' : clips[i] ? '다시 녹음' : '녹음'}
            >
              {rec === i ? <Square size={16} /> : clips[i] ? <Check size={16} /> : <Mic size={16} />}
            </button>
            {rec === i && <small className="jv-voice-rec">● 녹음 중 {secs.toFixed(1)}초 · 누르면 멈춤</small>}
          </li>
        ))}
      </ol>
      <div className="jv-voice-actions">
        <button className="jv-reset jv-go" onClick={() => void save()} disabled={next !== -1 || rec !== null}>
          내 목소리로 저장
        </button>
        {enrolled && <button className="jv-reset" onClick={() => void forget()}>내 목소리 초기화</button>}
      </div>
      <p className="jv-voice-status" role="status">{status}</p>
    </>
  );
}
