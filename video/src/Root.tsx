import { Composition } from 'remotion'
import { Launch, TOTAL_FRAMES } from './Launch'
import { FPS } from './timeline'

export const Root = () => <Composition id="Launch" component={Launch} durationInFrames={TOTAL_FRAMES} fps={FPS} width={1920} height={1080} />
